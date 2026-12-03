# Leave-group-out cross-validation: interpolation or extrapolation?
Simon Frost

- [Two models](#two-models)
- [Leave-one-out and leave-group-out
  cross-validation](#leave-one-out-and-leave-group-out-cross-validation)
- [Comparison with R-INLA](#comparison-with-r-inla)

The example is the temporal one of Adin, Krainski, Lenzi, Liu,
Martínez-Minaya and Rue (2024), *Automatic cross-validation in
structured models: is it time to leave out leave-one-out?*, Spatial
Statistics 62, 100843
([doi:10.1016/j.spasta.2024.100843](https://doi.org/10.1016/j.spasta.2024.100843);
code in
[INLA_groupCV](https://github.com/spatialstatisticsupna/INLA_groupCV)).
Imperfect observations of shortwave radiation $x_t$ and surface
temperature $y_t$ are simulated at $t = 1, \dots, 2000$: $x$ is a
stationary AR(1) process with correlation 0.9 and unit variance, and
$y_t = 30 + x_t + \epsilon_t$ with $\epsilon_t \sim N(0, 0.05^2)$
(`data.R`, with the paper’s seed). The [R companion](R/14_group_cv.qmd)
fits the same models with R-INLA.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie, Statistics
using IntegratedNestedLaplaceApproximation: model_gcpo
include("../parity.jl")
temperature = CSV.read("temperature.csv", DataFrame)
describe(temperature[:, [:radiation_sq, :temperature]], :min, :median, :mean, :max)
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable     |      min |    median |     mean |     max |
|----:|:-------------|---------:|----------:|---------:|--------:|
|     | Symbol       |  Float64 |   Float64 |  Float64 | Float64 |
|   1 | radiation_sq | -7.85168 | 0.0173956 | 0.173988 | 8.79045 |
|   2 | temperature  |  27.1842 |   30.1333 |  30.1256 |  32.909 |

</div>

## Two models

The first model explains temperature by a regression on the signed
square of radiation, $x_t |x_t|$, a deliberately imperfect covariate;
the second has no covariate but an AR(1) process in time,

$$\text{M1: } y_t = \beta_0 + \beta_1 x_t |x_t| + e_t, \qquad
\text{M2: } y_t = \beta_0 + u_t + e_t, \quad u \sim \text{AR(1)},$$

with R-INLA’s default priors. As in the paper’s code, the observation
precision of M2 is fixed, at $\exp(\log(1 / 0.05)) = 20$ (the precision
of the simulated noise is $1/0.05^2 = 400$). R-INLA writes initial
values, and so fixed ones, to its model file with seven significant
digits, so the log precision it fixes is 2.995732 rather than
$\log 20 = 2.99573227\ldots$; `INLACompat()` rounds it in the same way.

``` julia
linear = @inlaformula(temperature ~ 1 + radiation_sq)
ar1 = @inlaformula(temperature ~ 1 + f(time, AR1()))
ar1_family = Likelihood(Normal; precision = (initial = log(1 / 0.05), fixed = true))
options = (cmin = 0, dic = true, waic = true, cpo = true)
fit_linear = inla(linear, temperature; options...)
fit_ar1 = inla(ar1, temperature; family = ar1_family, options...)
fit_ar1.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for time | 1.28719 | 0.133846 | 1.03774 | 1.28338 | 1.56147 | 1.27931 |
| 2 | Rho for time | 0.912993 | 0.00937805 | 0.893799 | 0.913252 | 0.93049 | 0.913517 |

</div>

## Leave-one-out and leave-group-out cross-validation

The keyword `gcpo` computes the predictive density of each observation
$y_i$ given the data without a group $I_i \ni i$ of observations,
$\pi(y_i \mid y_{-I_i})$, integrating over the hyperparameters (R-INLA’s
`control.gcpo`). With `num_level_sets = -1` the groups are single
observations, which is leave-one-out cross-validation (LOOCV). Unlike
R-INLA, which computes them during the fit, `model_gcpo` computes them
from a fitted model, so one fit serves every grouping. The values
approximate the CPO values, which are computed another way: closely for
the linear model, to within 8% for the AR(1) model:

``` julia
cv(f, options) = model_gcpo(f.compiled.model, f.theta, f.latent, options)
loo = GCPOOptions(num_level_sets = -1)
loo_linear, loo_ar1 = cv(fit_linear, loo), cv(fit_ar1, loo)
(linear = maximum(abs.(loo_linear.gcpo ./ fit_linear.cpo.cpo .- 1)), ar1 = maximum(abs.(loo_ar1.gcpo ./ fit_ar1.cpo.cpo .- 1)))
```

    (linear = 1.5460338252282213e-5, ar1 = 0.0779059453501787)

LOOCV asks how well a model interpolates: the AR(1) model predicts $y_t$
from $y_{t-1}$ and $y_{t+1}$ almost perfectly. To ask instead how well a
model predicts without the observations that are informative about
$y_i$, leave-group-out cross-validation (LGOCV) builds each group
automatically from the correlations of the linear predictors, here
adding up to `num_level_sets = 3` level sets of the absolute correlation
with $\eta_i$. The correlations come from the prior
(`strategy = :prior`) or the posterior (`:posterior`) of the AR(1)
model, and the same groups are then used for the linear model, so that
both models answer the same question.

``` julia
groups_of(g) = [group.idx for group in g.groups]
lgo = map((prior = :prior, posterior = :posterior)) do strategy
    ar1_cv = cv(fit_ar1, GCPOOptions(num_level_sets = 3, strategy = strategy))
    (ar1 = ar1_cv, linear = cv(fit_linear, GCPOOptions(groups = groups_of(ar1_cv))))
end
DataFrame(size = 3:5, prior = [count(==(k), length.(groups_of(lgo.prior.ar1))) for k in 3:5],
          posterior = [count(==(k), length.(groups_of(lgo.posterior.ar1))) for k in 3:5])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  size | prior | posterior |
|----:|------:|------:|----------:|
|     | Int64 | Int64 |     Int64 |
|   1 |     3 |     2 |         4 |
|   2 |     4 |     2 |         2 |
|   3 |     5 |  1996 |      1994 |

</div>

``` julia
lgo.prior.ar1.groups[1000]
```

    IntegratedNestedLaplaceApproximation.GCPOGroup([998, 999, 1000, 1001, 1002], [0.8323836242877423, 0.9123506038183686, 1.0, 0.9123506038183686, 0.8323836242877423])

The scores are the logarithmic score
$-\frac1n \sum_i \log \pi(y_i \mid y_{-I_i})$ and the mean squared
prediction error of the predictive means:

``` julia
scores(g) = (LS = -mean(log.(g.gcpo)), MSPE = mean((g.mean .- temperature.temperature) .^ 2))
criteria(f, loo_cv, prior_cv, posterior_cv) =
    (DIC = f.dic.dic, WAIC = f.waic.waic, LOOCV_LS = scores(loo_cv).LS, LOOCV_MSPE = scores(loo_cv).MSPE,
     prior_LS = scores(prior_cv).LS, prior_MSPE = scores(prior_cv).MSPE,
     posterior_LS = scores(posterior_cv).LS, posterior_MSPE = scores(posterior_cv).MSPE)
scores_table = DataFrame([criteria(fit_linear, loo_linear, lgo.prior.linear, lgo.posterior.linear),
                   criteria(fit_ar1, loo_ar1, lgo.prior.ar1, lgo.posterior.ar1)])
insertcols!(scores_table, 1, :model => ["linear", "ar1"])
transform(scores_table, names(scores_table, Number) .=> (x -> round.(x; digits = 3)); renamecols = false)
```

<div><div style = "float: left;"><span>2×9 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | DIC | WAIC | LOOCV_LS | LOOCV_MSPE | prior_LS | prior_MSPE | posterior_LS | posterior_MSPE |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | linear | 1503.03 | 1507.71 | 0.377 | 0.125 | 0.384 | 0.126 | 0.384 | 0.126 |
| 2 | ar1 | 846.261 | 622.329 | 0.349 | 0.116 | 0.825 | 0.303 | 0.824 | 0.302 |

</div>

DIC, WAIC and LOOCV all prefer the AR(1) model, which interpolates the
series; with the groups removed, the linear model predicts better.

``` julia
x = temperature.radiation_sq
o = sortperm(x)
figure = Figure(size = (650, 420))
axis = Axis(figure[1, 1]; xlabel = "signed square of radiation", ylabel = "temperature", limits = (nothing, (25, 35)))
scatter!(axis, x, temperature.temperature; color = :grey, markersize = 5)
scatter!(axis, x, fit_ar1.summary_fitted_values[!, "0.5quant"]; color = :red, markersize = 2, label = "AR(1)")
lines!(axis, x[o], fit_linear.summary_fitted_values[o, "0.5quant"]; color = :blue, linewidth = 2, label = "linear")
axislegend(axis; position = :lt)
figure
```

<div id="fig-fit">

<img src="14_group_cv_files/figure-commonmark/fig-fit-output-1.png"
width="650" height="420" />

Figure 1: Temperature against the signed square of radiation, with the
posterior medians of the fitted values of the linear (blue) and AR(1)
(red) models.

</div>

## Comparison with R-INLA

The same models under `INLACompat()`, which reproduces R-INLA’s
approximations with R-INLA’s GPL-licensed numerics from the companion
package INLACompatGPL (loaded above):

``` julia
compat = INLACompat()
fit_linear_compat = inla(linear, temperature; options..., numerics = compat)
fit_ar1_compat = inla(ar1, temperature; family = ar1_family, options..., numerics = compat)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fit_ar1_compat.summary_hyperpar, r.loo_ar1.summary_hyperpar)
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name               |   R mean | Julia mean |       R sd |   Julia sd |
|----:|:-------------------|---------:|-----------:|-----------:|-----------:|
|     | String             |  Float64 |    Float64 |    Float64 |    Float64 |
|   1 | Precision for time |  1.28657 |    1.28657 |   0.134086 |   0.134086 |
|   2 | Rho for time       | 0.912971 |   0.912971 | 0.00940663 | 0.00940663 |

</div>

The largest differences from R-INLA, in units of R-INLA’s posterior
standard deviation (absolute differences for the marginal likelihood,
DIC and WAIC; 0 is bit for bit): `INLACompat()` against R-INLA with the
fixes of the bugs that this package fixes (the reference; see the
[vignettes’ README](../README.md)) and against the official R-INLA, and
exact numerics against R-INLA with the fixes. The fits do not depend on
the groups, so one table per model covers R-INLA’s three fits of it. The
linear model:

``` julia
parity(r.loo_linear, r_official.loo_linear; INLACompat = fit_linear_compat, Exact = fit_linear)
```

<div><div style = "float: left;"><span>5×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 5.0e-06                | 6.9e-04 |
|   2 | Hyperparameters (sd)    | 0          | 1.8e-04                | 3.7e-04 |
|   3 | Log marginal likelihood | 0          | 1.9e-04                | 3.9e-01 |
|   4 | DIC                     | 0          | 1.1e-04                | 1.9e-05 |
|   5 | WAIC                    | 0          | 1.2e-04                | 3.9e-04 |

</div>

and the AR(1) model:

``` julia
parity(r.loo_ar1, r_official.loo_ar1; INLACompat = fit_ar1_compat, Exact = fit_ar1)
```

<div><div style = "float: left;"><span>5×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 5.8e-07                | 9.8e-04 |
|   2 | Hyperparameters (sd)    | 0          | 1.5e-04                | 1.7e-02 |
|   3 | Log marginal likelihood | 0          | 3.5e-04                | 4.5e-01 |
|   4 | DIC                     | 0          | 1.4e-04                | 9.0e-01 |
|   5 | WAIC                    | 0          | 9.3e-04                | 2.5e-01 |

</div>

Under `INLACompat()` both fits are R-INLA’s bit for bit: every summary,
both log marginal likelihoods, DIC and WAIC. That holds for R-INLA with
the fixes. The official R-INLA differs from it by up to 1.8e-4 posterior
standard deviations and 9.3e-4 in WAIC (the AR(1) model): its skewness
correction of the hyperparameters’ standard deviations starts one of its
two evaluations of $\log\tilde\pi(\theta \mid y)$ from the latent field
that the other left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start);
the data are Gaussian, so there is no VB correction), which with the
rough log posterior of these data (below) changes more than the last
digits. The modes of transformed marginals (hrue/r-inla#130, item 15)
differ too, and the tables leave them out. The groups are those of
R-INLA (the same sizes for every observation), and under `INLACompat()`
the cross-validation scores agree with R-INLA’s to 5e-15 or better:
GCPO’s dense solves are the package’s, not R-INLA’s GSL and TAUCS, so
they round differently (a computation outside the inference algorithm;
the guide [Numerics and parity](../../docs/src/guide/numerics.md)
describes what `INLACompat()` reproduces):

``` julia
loo_compat = (linear = cv(fit_linear_compat, loo), ar1 = cv(fit_ar1_compat, loo))
lgo_compat = map((prior = :prior, posterior = :posterior)) do strategy
    ar1_cv = cv(fit_ar1_compat, GCPOOptions(num_level_sets = 3, strategy = strategy))
    (ar1 = ar1_cv, linear = cv(fit_linear_compat, GCPOOptions(groups = groups_of(ar1_cv))))
end
compat_cv = (loo_linear = loo_compat.linear, loo_ar1 = loo_compat.ar1,
             prior_linear = lgo_compat.prior.linear, prior_ar1 = lgo_compat.prior.ar1,
             posterior_linear = lgo_compat.posterior.linear, posterior_ar1 = lgo_compat.posterior.ar1)
exact_cv = (loo_linear = loo_linear, loo_ar1 = loo_ar1, prior_linear = lgo.prior.linear, prior_ar1 = lgo.prior.ar1,
            posterior_linear = lgo.posterior.linear, posterior_ar1 = lgo.posterior.ar1)
DataFrame(fit = collect(String.(keys(compat_cv))),
          same_groups = [length.(groups_of(compat_cv[k])) == numbers(r[k].group_sizes) for k in keys(compat_cv)],
          LS_INLACompat = [abs(scores(compat_cv[k]).LS - r[k].gcpo.LS) for k in keys(compat_cv)],
          LS_Exact = [abs(scores(exact_cv[k]).LS - r[k].gcpo.LS) for k in keys(compat_cv)],
          MSPE_INLACompat = [abs(scores(compat_cv[k]).MSPE - r[k].gcpo.MSPE) for k in keys(compat_cv)])
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | fit              | same_groups | LS_INLACompat |   LS_Exact | MSPE_INLACompat |
|----:|:-----------------|------------:|--------------:|-----------:|----------------:|
|     | String           |        Bool |       Float64 |    Float64 |         Float64 |
|   1 | loo_linear       |        true |   5.55112e-17 |  3.6244e-8 |     1.38778e-17 |
|   2 | loo_ar1          |        true |           0.0 | 1.80732e-5 |             0.0 |
|   3 | prior_linear     |        true |   1.11022e-16 | 1.59864e-6 |     2.77556e-17 |
|   4 | prior_ar1        |        true |   4.77396e-15 | 3.12246e-5 |     2.44249e-15 |
|   5 | posterior_linear |        true |   1.11022e-16 | 1.59848e-6 |     2.77556e-17 |
|   6 | posterior_ar1    |        true |   4.88498e-15 |  3.0768e-5 |       2.498e-15 |

</div>

Exact numerics differ more, through R-INLA’s treatment of Gaussian data:
it recomputes the constant term of its quadratic expansion of each
log-likelihood by three-point finite differences with step $10^{-4}$,
and with temperatures near 30 their rounding errors make
$\log\tilde\pi(\theta \mid y)$ rough at the scale of $10^{-4}$: at
R-INLA’s integration points of the linear model, its values deviate from
a smooth curve in $\theta$ by up to $2 \times 10^{-4}$. `INLACompat()`
computes the same terms bit for bit, and its optimiser stops where
R-INLA’s does; exact numerics have no such noise. Their modes of the
hyperparameters, the integration over them, DIC and WAIC (sums over 2000
observations) move accordingly: by $4\times 10^{-4}$ in the log
precision of the linear model. For the AR(1) model the posterior of
$\theta_2 = \log((1 + \rho)/(1 - \rho))$ is flat near its mode, and
exact numerics’ mode is $7.5\times 10^{-4}$ from R-INLA’s stopping point
in $\theta_2$, which moves the summaries of the hyperparameters, DIC (by
0.9), WAIC and the cross-validation scores of the AR(1) model:

``` julia
DataFrame(model = ["linear", "ar1"], R = [string(round.(Float64.(r[k].mode_theta); digits = 5)) for k in (:loo_linear, :loo_ar1)],
          INLACompat = [string(round.(f.theta.mode.θ; digits = 5)) for f in (fit_linear_compat, fit_ar1_compat)],
          Exact = [string(round.(f.theta.mode.θ; digits = 5)) for f in (fit_linear, fit_ar1)])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  | R                    | INLACompat           | Exact                |
|----:|:-------|:---------------------|:---------------------|:---------------------|
|     | String | String               | String               | String               |
|   1 | linear | \[2.0898\]           | \[2.0898\]           | \[2.08936\]          |
|   2 | ar1    | \[0.25827, 3.08283\] | \[0.25827, 3.08283\] | \[0.25855, 3.08358\] |

</div>
