# inlabru: shared components across likelihoods, and a non-linear predictor
Simon Frost

- [Two point patterns sharing
  components](#two-point-patterns-sharing-components)
- [One point pattern over space and
  group](#one-point-pattern-over-space-and-group)
- [Counts in plots: a non-linear
  predictor](#counts-in-plots-a-non-linear-predictor)

inlabru’s gorilla data are the locations of 647 gorilla nests in the
Kagwene Gorilla Sanctuary, Cameroon, built by two groups (“major” and
“minor”), within the boundary of the survey area. This vignette fits a
joint model of the two groups’ point patterns, which share components,
and a non-linear predictor: counts of nests in plots, from an intensity
integrated over each plot. The [R
companion](R/19_inlabru_multilikelihood.qmd) fits the same models with
inlabru and writes the data (inlabru’s, licensed GPL ≥ 2, so not checked
in) and the mesh. Render it first.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, Random, CairoMakie
using IntegratedNestedLaplaceApproximation: Polygon
include("../parity.jl")
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
vertices = Matrix(CSV.read("mesh_vertices.csv", DataFrame))
triangles = Matrix(CSV.read("mesh_triangles.csv", DataFrame))
mesh = TriangleMesh(vertices, triangles)
nests = CSV.read("nests.csv", DataFrame)
boundary = Polygon(Matrix(CSV.read("boundary.csv", DataFrame)))
combine(groupby(nests, :group), nrow => :nests)
```

<div><div style = "float: left;"><span>2×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | group     | nests |
|----:|:----------|------:|
|     | DataStri… | Int64 |
|   1 | major     |   350 |
|   2 | minor     |   297 |

</div>

Each model is fitted under `ExactNumerics` (the default) and
`INLACompat`, which reproduces inlabru’s and R-INLA’s approximations,
with their GPL-licensed numerics from the companion package
INLACompatGPL (loaded above). The comparisons are with inlabru, R-INLA
and fmesher with the fixes of the bugs that this package fixes (the
reference; see the [vignettes’ README](../README.md)), and for
`INLACompat` also with the official builds: the largest differences, in
units of the reference’s posterior standard deviations (absolute
differences for the marginal likelihood; 0 is bit for bit). The
comparison with inlabru adds the fields’ summaries (every fifth mesh
node) and the number of INLA runs to the table of `parity`:

``` julia
rows_sd_units(ours, rr) =
    maximum(maximum(abs.(ours[!, c] .- numbers(rr[Symbol(c)])) ./ numbers(rr[:sd])) for c in SUMMARY_COLUMNS)
function field_difference(f, rr, name)
    rows = rr.summary_random_rows[Symbol(name)]
    return rows_sd_units(f.summary_random[name][Int.(rows[:row]), :], rows)
end
function comparison(key, fits, fields)
    table = parity(r[key], r_official[key]; INLACompat = fits[1], Exact = fits[2])
    for name in fields
        add_row!(table, "Field $name, every fifth node (sd)", (f, rr) -> field_difference(f, rr, name))
    end
    add_row!(table, "INLA runs (inlabru's)", (f, rr) -> "$(length(f.iterations.states)) ($(rr.n_inla))"; format = identity)
end
theta_modes(rr, fits) = DataFrame("θ" => fits[1].theta.names, "inlabru" => numbers(rr.mode_theta),
                                  "INLACompat" => fits[1].theta.mode.θ, "Exact" => fits[2].theta.mode.θ);
```

## Two point patterns sharing components

With $\lambda_{\text{major}}$ and $\lambda_{\text{minor}}$ the
intensities of the two groups’ nests,

$$\log \lambda_{\text{major}}(s) = \beta_0 + c(s) + \tfrac12 d(s), \qquad
\log \lambda_{\text{minor}}(s) = \beta_0 + c(s) - \tfrac12 d(s),$$

where the common field $c$ and the difference field $d$ are Matérn
fields with the same PC priors: the probability that the range is below
0.1 km is 0.01, and the probability that the standard deviation exceeds
1 is 0.01. Each group is a Cox-process observation model
(`family = :cp`) over the survey area, and the two share the intercept
and both fields.

``` julia
matern = spde2_pcmatern(mesh; prior_range = (0.1, 0.01), prior_sigma = (1.0, 0.01))
effects = @inlaformula(~ Common((x, y), matern) + Difference((x, y), matern) + Intercept(1))
major, minor = nests[nests.group .== "major", :], nests[nests.group .== "minor", :]
obs_major = observation(@inlaformula((x, y) ~ Intercept + Common + Difference / 2), major; family = :cp,
                        domain = mesh, samplers = boundary)
obs_minor = observation(@inlaformula((x, y) ~ Intercept + Common - Difference / 2), minor; family = :cp,
                        domain = mesh, samplers = boundary)
fit_joint = inla(effects, obs_major, obs_minor; cmin = 0)
fit_joint_compat = inla(effects, obs_major, obs_minor; numerics = INLACompat(), cmin = 0)
fit_joint.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name      |     mean |      sd | 0.025quant | 0.5quant | 0.975quant |     mode |       kld |
|----:|:----------|---------:|--------:|-----------:|---------:|-----------:|---------:|----------:|
|     | String    |  Float64 | Float64 |    Float64 |  Float64 |    Float64 |  Float64 |   Float64 |
|   1 | Intercept | -1.34746 | 1.44689 |   -4.51109 |  -1.2537 |    1.29212 | -1.08903 | 0.0181635 |

</div>

``` julia
fit_joint.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Range for Common | 3.16256 | 0.63397 | 2.12671 | 3.09041 | 4.59931 | 2.94454 |
| 2 | Stdev for Common | 2.19132 | 0.365322 | 1.57524 | 2.15615 | 3.00231 | 2.08321 |
| 3 | Range for Difference | 1.97519 | 2.60505 | 0.163347 | 1.19283 | 8.54238 | 0.427727 |
| 4 | Stdev for Difference | 0.160247 | 0.095754 | 0.0355217 | 0.141298 | 0.395588 | 0.0955626 |

</div>

`Difference / 2` is linear in the latent field, but neither inlabru nor
this package detects it: both treat the predictor as non-linear and fit
by iterated INLA, whose linearisation is exact here, so each run fits
the same model from a different starting point.

``` julia
comparison(:joint, (fit_joint_compat, fit_joint), ("Common", "Difference"))
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 0 | 3.1e-05 | 2.8e-03 |
| 2 | Hyperparameters (sd) | 0 | 3.4e-04 | 5.0e-02 |
| 3 | Log marginal likelihood | 0 | 1.5e-05 | 2.3e+00 |
| 4 | Field Common, every fifth node (sd) | 0 | 3.1e-05 | 2.7e-03 |
| 5 | Field Difference, every fifth node (sd) | 0 | 4.1e-05 | 3.9e-02 |
| 6 | INLA runs (inlabru's) | 4 (4) | 4 (4) | 3 (4) |

</div>

Under `INLACompat` the fit is that of inlabru with the fixed builds bit
for bit: the same four INLA runs, every summary, the fields, the θ-modes
(below) and the marginal likelihoods. With the official builds it
differs by up to 3.4e-4 posterior standard deviations (the
hyperparameters), through the fix of R-INLA’s skewness correction of the
hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which each of inlabru’s runs makes; the modes of transformed marginals
(hrue/r-inla#130, item 15) differ too, and the tables leave them out.
Under `ExactNumerics` each run’s θ-mode is converged, and the iterations
go on to their fixed point, which they reach after three runs; the
summaries differ from inlabru’s by up to 4e-2 sd (the difference field)
and 5e-2 sd (the hyperparameters). The difference field is weakly
identified (its range has posterior sd 2.6 on a mean of 2), and the
upper tails of its hyperparameters’ marginals move most: inlabru’s own
two fits of this posterior, as two likelihoods and as one over space and
group (below), differ by up to 1.9e-2 sd there. The `integration`
marginal likelihood of exact numerics has no design offset (2.3 here);
the Gaussian estimates agree to 6e-5.

``` julia
theta_modes(r.joint, (fit_joint_compat, fit_joint))
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | θ                         |  inlabru | INLACompat |    Exact |
|----:|:--------------------------|---------:|-----------:|---------:|
|     | String                    |  Float64 |    Float64 |  Float64 |
|   1 | log(Range) for Common     |  1.11531 |    1.11531 |  1.11508 |
|   2 | log(Stdev) for Common     |  0.75882 |    0.75882 | 0.758831 |
|   3 | log(Range) for Difference | 0.192831 |   0.192831 | 0.187105 |
|   4 | log(Stdev) for Difference | -1.75733 |   -1.75733 | -1.75745 |

</div>

``` julia
outline = Matrix(CSV.read("boundary.csv", DataFrame))
figure = Figure(size = (900, 420))
for (k, name) in enumerate(("Common", "Difference"))
    axis = Axis(figure[1, 2k - 1]; title = lowercase(name), aspect = DataAspect())
    plot = mesh!(axis, vertices, triangles; color = fit_joint.summary_random[name].mean, colormap = :viridis)
    lines!(axis, outline[:, 1], outline[:, 2]; color = :black)
    scatter!(axis, nests.x, nests.y; color = ifelse.(nests.group .== "major", :black, :red), markersize = 2)
    limits!(axis, extrema(outline[:, 1])..., extrema(outline[:, 2])...)
    Colorbar(figure[1, 2k], plot)
end
figure
```

<div id="fig-joint">

<img
src="19_inlabru_multilikelihood_files/figure-commonmark/fig-joint-output-1.png"
width="900" height="420" />

Figure 1: Posterior means of the common field (left) and the difference
field (right), with the major (black) and minor (red) nests.

</div>

## One point pattern over space and group

The same model is a single Cox process over the product of space and a
group indicator $g$ (1 for major, 0 for minor), integrated over
$g \in \{0, 1\}$:

$$\log \lambda(s, g) = \beta_0 + c(s) + (g - \tfrac12)\, d(s).$$

The domain is the product of the mesh and the two values of $g$; the
samplers restrict space to the survey area.

``` julia
nests.group_major = Float64.(nests.group .== "major")
obs_product = observation(@inlaformula(_ ~ Intercept + Common + (group_major - 0.5) * Difference), nests;
                          family = :cp, domain = [(:x, :y) => mesh, :group_major => [0.0, 1.0]],
                          samplers = [(:x, :y) => boundary])
fit_product = inla(effects, obs_product; cmin = 0)
fit_product_compat = inla(effects, obs_product; numerics = INLACompat(), cmin = 0)
fit_product.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Range for Common | 3.16256 | 0.63397 | 2.12671 | 3.09041 | 4.59931 | 2.94454 |
| 2 | Stdev for Common | 2.19132 | 0.365322 | 1.57524 | 2.15615 | 3.00231 | 2.08321 |
| 3 | Range for Difference | 1.97519 | 2.60505 | 0.163347 | 1.19283 | 8.54238 | 0.427727 |
| 4 | Stdev for Difference | 0.160247 | 0.095754 | 0.0355217 | 0.141298 | 0.395588 | 0.0955626 |

</div>

The two fits are of the same posterior. Under `ExactNumerics`, whose
θ-modes are converged, their summaries agree to all the digits shown:

``` julia
DataFrame(name = fit_joint.summary_hyperpar.name, two_likelihoods = fit_joint.summary_hyperpar.mean,
          one_likelihood = fit_product.summary_hyperpar.mean)
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                 | two_likelihoods | one_likelihood |
|----:|:---------------------|----------------:|---------------:|
|     | String               |         Float64 |        Float64 |
|   1 | Range for Common     |         3.16256 |        3.16256 |
|   2 | Stdev for Common     |         2.19132 |        2.19132 |
|   3 | Range for Difference |         1.97519 |        1.97519 |
|   4 | Stdev for Difference |        0.160247 |       0.160247 |

</div>

``` julia
comparison(:product, (fit_product_compat, fit_product), ("Common", "Difference"))
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 0 | 2.5e-04 | 2.6e-03 |
| 2 | Hyperparameters (sd) | 0 | 5.5e-03 | 3.1e-02 |
| 3 | Log marginal likelihood | 0 | 8.8e-04 | 2.3e+00 |
| 4 | Field Common, every fifth node (sd) | 0 | 2.9e-04 | 2.6e-03 |
| 5 | Field Difference, every fifth node (sd) | 0 | 3.9e-03 | 3.6e-02 |
| 6 | INLA runs (inlabru's) | 4 (4) | 4 (4) | 3 (4) |

</div>

Under `INLACompat` the fit is again inlabru’s bit for bit, in four INLA
runs, as inlabru’s; with the official builds it differs more than the
joint model’s, by up to 5.5e-3 posterior standard deviations (the
hyperparameters) and 8.8e-4 in the log marginal likelihood, through the
same fix ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
carried through inlabru’s iterations. inlabru’s two fits of the
posterior differ from each other by up to 6e-3 sd in the difference
field and 1.9e-2 sd in the hyperparameters (and 3e-3 in the Gaussian
estimate of the log marginal likelihood): each stops after four runs,
within inlabru’s tolerance of the fixed point of its iterations, at a
point that depends on the path. Under `ExactNumerics`, which goes on to
the fixed point, the two fits agree, and their differences from inlabru
are as for the joint model.

``` julia
theta_modes(r.product, (fit_product_compat, fit_product))
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | θ                         |  inlabru | INLACompat |    Exact |
|----:|:--------------------------|---------:|-----------:|---------:|
|     | String                    |  Float64 |    Float64 |  Float64 |
|   1 | log(Range) for Common     |   1.1151 |     1.1151 |  1.11508 |
|   2 | log(Stdev) for Common     | 0.759016 |   0.759016 | 0.758831 |
|   3 | log(Range) for Difference | 0.186572 |   0.186572 | 0.187105 |
|   4 | log(Stdev) for Difference | -1.75664 |   -1.75664 | -1.75745 |

</div>

## Counts in plots: a non-linear predictor

Suppose only the numbers of nests in 28 square plots had been recorded.
Under the log-Gaussian Cox process with intensity
$\lambda(s) = \exp\{\beta_0 + u(s)\}$, the count in plot $P_j$ is
Poisson with mean

$$\Lambda_j = \int_{P_j} \lambda(s)\, ds \approx \sum_k w_{jk} \exp\{\beta_0 + u(s_{jk})\},$$

with integration points $s_{jk}$ and weights $w_{jk}$ over the plot
(fmesher’s `fm_int`, written by the R companion). The predictor,
$\log \Lambda_j$, is a log-sum-exp of the latent field, non-linear, so
it is fitted by iterated INLA: `aggregate = :logsumexp` evaluates
$\beta_0 + u$ at the integration points (blocks given by the plots) and
aggregates it into the plots’ rows.

``` julia
counts = CSV.read("counts.csv", DataFrame)
ips = CSV.read("plot_integration_points.csv", DataFrame)
effects_counts = @inlaformula(~ field((x, y), matern) + Intercept(1))
obs_counts = observation(@inlaformula(count ~ Intercept + field), ips; family = Poisson(), response_data = counts,
                         aggregate = :logsumexp, aggregate_block = :plot, aggregate_weights = :weight)
fit_counts = inla(effects_counts, obs_counts; cmin = 0)
fit_counts_compat = inla(effects_counts, obs_counts; numerics = INLACompat(), cmin = 0)
fit_counts.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name      |     mean |      sd | 0.025quant | 0.5quant | 0.975quant |     mode |       kld |
|----:|:----------|---------:|--------:|-----------:|---------:|-----------:|---------:|----------:|
|     | String    |  Float64 | Float64 |    Float64 |  Float64 |    Float64 |  Float64 |   Float64 |
|   1 | Intercept | 0.248159 | 1.20443 |    -2.4187 | 0.350508 |    2.32342 | 0.536411 | 0.0269912 |

</div>

``` julia
fit_counts.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:----------------|--------:|---------:|-----------:|---------:|-----------:|--------:|
|     | String          | Float64 |  Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Range for field | 2.36818 | 0.753646 |    1.23685 |  2.25295 |    4.15658 | 2.04005 |
|   2 | Stdev for field | 2.10045 | 0.381521 |    1.45923 |   2.0635 |    2.94904 |  1.9893 |

</div>

``` julia
comparison(:counts, (fit_counts_compat, fit_counts), ("field",))
```

<div><div style = "float: left;"><span>5×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 0 | 4.5e-05 | 8.8e-03 |
| 2 | Hyperparameters (sd) | 0 | 7.0e-05 | 1.8e-02 |
| 3 | Log marginal likelihood | 0 | 1.5e-06 | 4.4e-01 |
| 4 | Field field, every fifth node (sd) | 0 | 3.7e-05 | 5.3e-03 |
| 5 | INLA runs (inlabru's) | 6 (6) | 6 (6) | 16 (6) |

</div>

The predictor is non-linear. Under `INLACompat` the fit is that of
inlabru with the fixed builds bit for bit, in inlabru’s six INLA runs,
and with the official builds it differs by up to 7e-5 posterior standard
deviations (the hyperparameters), through the same fix of R-INLA
([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).
`ExactNumerics` takes 16 runs: it stops at the fixed point of the
iterations (when the modes and the linearisation point move by less than
1e-8 posterior sd), not when they move by less than inlabru’s 10% of a
posterior sd, so that its result does not depend on the path of the line
search. Its summaries differ from inlabru’s by up to 9e-3 sd
(intercept), 5e-3 sd (field) and 2e-2 sd (hyperparameters), from the
converged θ-modes and the exact marginals, and the marginal likelihood
by R-INLA’s design offset (0.44).

``` julia
theta_modes(r.counts, (fit_counts_compat, fit_counts))
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | θ                    |  inlabru | INLACompat |    Exact |
|----:|:---------------------|---------:|-----------:|---------:|
|     | String               |  Float64 |    Float64 |  Float64 |
|   1 | log(Range) for field | 0.805091 |   0.805091 | 0.805166 |
|   2 | log(Stdev) for field | 0.718501 |   0.718501 | 0.718553 |

</div>

The posterior expected counts in the plots, from 1000 posterior samples
(Monte Carlo estimates), against the observed counts. `$block_sums(...)`
is called once on the vectors of all integration points, rather than
element by element:

``` julia
block_sums(v, block) = [sum(v[block .== b]) for b in sort(unique(block))]
expected = predict(fit_counts, ips, @inlaformula(~ $block_sums(weight * exp(Intercept + field), plot)); n = 1000,
                   rng = Xoshiro(20261125))
hcat(DataFrame(observed = counts.count), round.(expected[:, ["mean", "q0.025", "q0.5", "q0.975"]]; digits = 1))
```

<div><div style = "float: left;"><span>28×5 DataFrame</span></div><div style = "float: right; font-style: italic;"><span>3 rows omitted</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | observed |    mean |  q0.025 |    q0.5 |  q0.975 |
|----:|---------:|--------:|--------:|--------:|--------:|
|     |    Int64 | Float64 | Float64 | Float64 | Float64 |
|   1 |        0 |     0.2 |     0.0 |     0.1 |     1.4 |
|   2 |        0 |     0.3 |     0.0 |     0.1 |     1.7 |
|   3 |        2 |     2.6 |     0.5 |     2.1 |     8.7 |
|   4 |        0 |     0.2 |     0.0 |     0.1 |     1.0 |
|   5 |        0 |     0.8 |     0.1 |     0.5 |     3.1 |
|   6 |       40 |    51.1 |    33.4 |    48.5 |    89.5 |
|   7 |        0 |     0.8 |     0.1 |     0.5 |     3.6 |
|   8 |       10 |    13.0 |     6.4 |    11.9 |    27.3 |
|   9 |       41 |    52.6 |    32.9 |    48.8 |    91.6 |
|  10 |        0 |     0.4 |     0.0 |     0.1 |     2.2 |
|  11 |        0 |     0.4 |     0.0 |     0.2 |     2.2 |
|  12 |        0 |     0.0 |     0.0 |     0.0 |     0.1 |
|  13 |        0 |     0.9 |     0.1 |     0.5 |     3.8 |
|   ⋮ |        ⋮ |       ⋮ |       ⋮ |       ⋮ |       ⋮ |
|  17 |       17 |    22.5 |    12.9 |    21.5 |    38.6 |
|  18 |        0 |     1.3 |     0.2 |     0.9 |     4.5 |
|  19 |       43 |    56.8 |    37.3 |    53.0 |   100.5 |
|  20 |        2 |     2.5 |     0.5 |     1.9 |     7.4 |
|  21 |       11 |    14.3 |     7.1 |    13.1 |    28.2 |
|  22 |        5 |     7.0 |     2.7 |     6.2 |    15.9 |
|  23 |        0 |     0.2 |     0.0 |     0.1 |     1.0 |
|  24 |        0 |     0.2 |     0.0 |     0.1 |     1.4 |
|  25 |       60 |    74.3 |    51.2 |    69.3 |   130.1 |
|  26 |        0 |     0.4 |     0.0 |     0.2 |     2.1 |
|  27 |        0 |     0.3 |     0.0 |     0.1 |     1.9 |
|  28 |        0 |     1.4 |     0.2 |     1.0 |     4.8 |

</div>

The posterior means exceed the counts in the plots with many nests: the
field’s standard deviation is about 2, so the posteriors of the expected
counts are right-skewed, and their medians are closer to the counts.
