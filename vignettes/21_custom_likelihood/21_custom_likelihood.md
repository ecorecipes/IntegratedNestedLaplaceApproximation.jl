# Adding a likelihood: the Conway–Maxwell–Poisson, and R-INLA’s families re-expressed
Simon Frost

- [The COM-Poisson in Julia](#the-com-poisson-in-julia)
- [Comparison with R-INLA’s cloglike](#comparison-with-r-inlas-cloglike)
- [The effort](#the-effort)
- [A built-in family, re-expressed](#a-built-in-family-re-expressed)

R-INLA adds a likelihood family by editing its tables of models (R), its
parser and its C code. A user can add one with `cloglike`: a C function
that answers R-INLA’s commands (the initial values, the log prior, the
log-likelihood and the CDF), compiled into a shared library and
registered with `inla.cloglike.define`. In
IntegratedNestedLaplaceApproximation.jl a family is one Julia object,
`Family(...)`: a link, named hyperparameters with their priors, and
either a Distributions.jl distribution or a log-density. Everything else
is derived from it: the derivatives, PIT, CPO, DIC and WAIC, censored
survival responses, fitted values and the names in the summaries.

This vignette adds a distribution that R-INLA lacks, the
Conway–Maxwell–Poisson (COM-Poisson). It is a natural test of both
interfaces: its normalising constant is an infinite series, so neither
R-INLA nor Distributions.jl provides it, and it handles counts less
dispersed than the Poisson’s, which R-INLA’s count families (Poisson,
negative binomial, and the generalised Poisson only within limits) do
not. With log link $\log\mu_i = \eta_i$ and dispersion $\nu = e^\theta$,

$$P(Y_i = y) = \frac{(\mu_i^y / y!)^\nu}{Z(\mu_i, \nu)}, \qquad
Z(\mu, \nu) = \sum_{j \ge 0} \left(\frac{\mu^j}{j!}\right)^\nu,$$

so that $\nu > 1$ gives underdispersed counts, $\nu < 1$ overdispersed
ones, and $\nu = 1$ the Poisson. The model has two covariates and an
independent random effect per group, $\eta_i = \beta_0 + \beta_1 x_i +
\beta_2 z_i + u_{g(i)}$ with $u_g \sim N(0, \tau^{-1})$, and
$\theta = \log\nu \sim N(0, 1)$. The [R
companion](R/21_custom_likelihood.qmd) fits it with R-INLA’s `cloglike`
([`compoisson.c`](compoisson.c)) to the same 300 simulated counts in 30
groups ($\nu = 2.5$).

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie
using SpecialFunctions: loggamma
include("../parity.jl")
counts = CSV.read("compoisson_counts.csv", DataFrame)
(mean = sum(counts.y) / nrow(counts), variance = sum(abs2, counts.y .- sum(counts.y) / nrow(counts)) / (nrow(counts) - 1))
```

    (mean = 2.4833333333333334, variance = 3.3074136008918615)

## The COM-Poisson in Julia

The log-density follows the C code of the R companion: the terms of $Z$
rise until $j \approx \mu$ and then fall faster than geometrically, so
they are summed relative to the largest until they are below $e^{-40}$
of it.

``` julia
function log_normaliser(logμ, ν)
    term(j) = ν * (j * logμ - loggamma(j + 1.0))
    jmax = 0
    while log(jmax + 1.0) < logμ
        jmax += 1
    end
    tmax = term(jmax)
    s, k = zero(tmax), 0
    while true
        t = term(k) - tmax
        s += exp(t)
        k > jmax && t < -40 && return tmax + log(s)
        k += 1
    end
end
compoisson_logpdf(y, logμ, ν) = ν * (y * logμ - loggamma(y + 1.0)) - log_normaliser(logμ, ν)
compoisson_cdf(y, logμ, ν) = sum(k -> exp(compoisson_logpdf(k, logμ, ν)), 0:Int(y))
```

    compoisson_cdf (generic function with 1 method)

The family is then a link, the hyperparameter (its transform and prior;
it is named “nu for the compoisson observations” by R-INLA’s convention)
and the functions of the response `y`, the mean parameter `μ = exp(η)`
and the hyperparameters `θ` on their own scale:

``` julia
compoisson = Family("compoisson"; link = LogLink(),
                    hyperparameters = (nu = (transform = LogTransform(), prior = GaussianPrior(0, 1)),),
                    logpdf = (y, μ, θ, aux) -> compoisson_logpdf(y, log(μ), θ.nu),
                    cdf = (y, μ, θ, aux) -> compoisson_cdf(y, log(μ), θ.nu),
                    check = (y, aux) -> isinteger(y) && y >= 0)
```

    Family("compoisson"; link = LogLink(), hyperparameters = (:nu,))

It is used like any built-in family:

``` julia
formula = @inlaformula(y ~ 1 + x + z + f(g, IID()))
options = (cmin = 0, dic = true, waic = true, cpo = true)
fit = inla(formula, counts; family = compoisson, options...)
fit.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 1.11337 | 0.055127 | 1.00348 | 1.11388 | 1.22039 | 1.11488 | 0.00056453 |
| 2 | x | 0.412174 | 0.0272401 | 0.359245 | 0.411994 | 0.46614 | 0.411646 | 0.000161371 |
| 3 | z | -0.407561 | 0.049776 | -0.50575 | -0.407375 | -0.310437 | -0.407016 | 6.24783e-5 |

</div>

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | nu for the compoisson observations | 2.14686 | 0.206939 | 1.76497 | 2.13907 | 2.57524 | 2.12597 |
| 2 | Precision for g | 19.9415 | 7.0501 | 9.60922 | 18.7957 | 36.8511 | 16.7008 |

</div>

The posterior of $\nu$ is far from the Poisson’s $\nu = 1$:

``` julia
marginal = fit.marginals_hyperpar["nu for the compoisson observations"]
ν = range(0.8, 3.0; length = 300)
figure = Figure(size = (600, 350))
axis = Axis(figure[1, 1]; xlabel = "ν", ylabel = "density")
lines!(axis, ν, pdf.(marginal, ν))
vlines!(axis, [1.0]; linestyle = :dash, color = :gray)
figure
```

<div id="fig-nu">

<img
src="21_custom_likelihood_files/figure-commonmark/fig-nu-output-1.png"
width="600" height="350" />

Figure 1: Posterior of the COM-Poisson dispersion ν; the dashed line, ν
= 1, is the Poisson.

</div>

and DIC and WAIC prefer it to a Poisson model, which overstates the
variability of the counts:

``` julia
fit_poisson = inla(formula, counts; family = Poisson(), cmin = 0, dic = true, waic = true)
DataFrame(model = ["COM-Poisson", "Poisson"], DIC = [fit.dic.dic, fit_poisson.dic.dic],
          WAIC = [fit.waic.waic, fit_poisson.waic.waic])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model       |     DIC |    WAIC |
|----:|:------------|--------:|--------:|
|     | String      | Float64 | Float64 |
|   1 | COM-Poisson | 911.149 | 910.999 |
|   2 | Poisson     | 972.385 | 964.928 |

</div>

## Comparison with R-INLA’s cloglike

`numerics = INLACompat()` follows R-INLA’s algorithm, with R-INLA’s
finite differences of the log-likelihood in place of automatic
derivatives, and R-INLA’s GPL-licensed numerics from the companion
package INLACompatGPL (loaded above):

``` julia
fit_compat = inla(formula, counts; family = compoisson, numerics = INLACompat(), options...)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fit_compat.summary_fixed, r.compoisson.summary_fixed)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    R mean | Julia mean |      R sd |  Julia sd |
|----:|:------------|----------:|-----------:|----------:|----------:|
|     | String      |   Float64 |    Float64 |   Float64 |   Float64 |
|   1 | (Intercept) |   1.11335 |    1.11335 | 0.0551367 | 0.0551368 |
|   2 | x           |  0.412181 |   0.412181 | 0.0272424 | 0.0272424 |
|   3 | z           | -0.407568 |  -0.407568 | 0.0497801 |   0.04978 |

</div>

R-INLA reports the dispersion on its internal scale as “Theta1 for
INLA.Data1”, so the hyperparameters are compared on the internal scale
($\log\nu$ and the log precision), and, since `cloglike`’s link is the
identity, its fitted values are the linear predictor. The largest
differences from R-INLA, in units of R-INLA’s posterior standard
deviation (absolute differences for the marginal likelihood, DIC and
WAIC, and relative ones for CPO; 0 is bit for bit): `INLACompat()`
against R-INLA with the fixes of the bugs that this package fixes (the
reference; see the [vignettes’ README](../README.md)) and against the
official R-INLA, and exact numerics against R-INLA with the fixes:

``` julia
function cloglike_parity(r, official; fits...)
    table = parity_table(r, official; fits...)
    add_row!(table, "Fixed effects (sd)", (f, rr) -> sd_units(f.summary_fixed, rr.summary_fixed))
    add_row!(table, "Hyperparameters, internal scale (sd)",
             (f, rr) -> sd_units(f.internal_summary_hyperpar, rr.internal_summary_hyperpar))
    add_row!(table, "Random effect g (sd)", (f, rr) -> sd_units(f.summary_random["g"], rr.summary_random[:g]))
    add_row!(table, "Linear predictor (sd)", (f, rr) -> sd_units(f.summary_linear_predictor, rr.summary_linear_predictor))
    add_row!(table, "Log marginal likelihood", (f, rr) -> abs(f.mlik.integration - rr.mlik.integration))
    add_row!(table, "DIC", (f, rr) -> abs(f.dic.dic - rr.dic.dic))
    add_row!(table, "WAIC", (f, rr) -> abs(f.waic.waic - rr.waic.waic))
    add_row!(table, "CPO (relative)", (f, rr) -> paired_maximum((x, y) -> abs(x / y - 1), f.cpo.cpo, numbers(rr.cpo.cpo)))
    add_row!(table, "PIT", (f, rr) -> paired_maximum((x, y) -> abs(x - y), f.cpo.pit, numbers(rr.cpo.pit)))
end
cloglike_parity(r.compoisson, r_official.compoisson; INLACompat = fit_compat, Exact = fit)
```

<div><div style = "float: left;"><span>9×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 2.8e-06 | 2.3e-06 | 1.6e-03 |
| 2 | Hyperparameters, internal scale (sd) | 2.5e-05 | 1.3e-05 | 1.2e-02 |
| 3 | Random effect g (sd) | 4.7e-06 | 3.3e-06 | 1.4e-03 |
| 4 | Linear predictor (sd) | 5.0e-06 | 4.4e-06 | 1.4e-03 |
| 5 | Log marginal likelihood | 1.8e-07 | 1.7e-07 | 4.4e-01 |
| 6 | DIC | 3.8e-05 | 2.9e-05 | 1.6e-03 |
| 7 | WAIC | 2.0e-05 | 1.5e-05 | 3.4e-04 |
| 8 | CPO (relative) | 4.5e-06 | 3.5e-06 | 1.8e-04 |
| 9 | PIT | 8.1e-07 | 6.1e-07 | 1.4e-05 |

</div>

Under `INLACompat()` the fits agree with R-INLA’s to a few hundred
thousandths of a posterior standard deviation, but not bit for bit: to
2.5e-5 with the fixes, and to 1.3e-5 with the official R-INLA, which
differs from R-INLA with the fixes by up to 2.2e-5 through the fix of
its skewness correction of the hyperparameters’ standard deviations
([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
and in the modes of transformed marginals (hrue/r-inla#130, item 15),
which the tables leave out. The log-likelihood is the same function in C
and in Julia, but evaluated with different implementations of `exp`,
`log` and `lgamma` (macOS’s C library in the compiled code, Julia’s and
SpecialFunctions.jl’s here), and R-INLA’s finite differences (step
$10^{-4}$) and optimiser amplify those last-bit differences: a user’s
log-likelihood is in Julia’s arithmetic, by design (the guide [Adding a
likelihood](../../docs/src/guide/likelihoods.md), section “R-INLA’s
arithmetic”). A family can also give R-INLA’s arithmetic itself under
`INLACompat()`, as a function of $\eta$ and the internal θ
(`compat = (logpdf = (y, η, θ, aux) -> ..., cdf = ...)`); that is how a
re-expressed R-INLA family reproduces R-INLA bit for bit. Exact numerics
differ where R-INLA approximates, as in the other vignettes: most
visibly in the marginal likelihood, whose “integration” estimate in
R-INLA carries an offset from its integration design, and in the
summaries of the hyperparameters.

## The effort

The same likelihood, defined each way:

|  | R-INLA’s `cloglike` | `Family` |
|:---|:---|:---|
| Code | [`compoisson.c`](compoisson.c): about 60 lines of C in one function that answers five commands (initial values, log prior, log-likelihood, CDF, quit) and allocates its results | about 20 lines of Julia, log-density and CDF included |
| Building | `R CMD SHLIB` against R-INLA’s `cgeneric.h`, with an empty `omp.h` for Apple’s compiler | none |
| Registering | `inla.cloglike.define(model, shlib)`, `family = "cloglike"`, `control.family = list(cloglike = ...)` and an `inla.mdata` response | `family = compoisson` |
| Link | the identity: the log link is coded in C | any link, `link = LogLink()` here |
| Hyperparameters | “Theta1 for INLA.Data1” on the internal scale, with the prior coded in C | named, on their own scale, with any prior, and overridden as for the built-in families (`Likelihood(compoisson; nu = PCPrecision(1, 0.01))`) |
| Derivatives | R-INLA’s finite differences | automatic (exact numerics) or R-INLA’s finite differences (`INLACompat()`) |
| Derived | CPO, PIT, DIC, WAIC | CPO, PIT, DIC, WAIC, censored and truncated survival responses from the CDF, fitted values, response checks, several likelihoods in one model |

## A built-in family, re-expressed

R-INLA’s negative binomial (`nbinomial`) with its names, prior and
initial value is a few lines with a Distributions.jl distribution:

``` julia
nb_size = Hyperparameter("log size for the nbinomial observations (1/overdispersion)", LogTransform(), PCMGamma(7),
                         log(10); user_name = "size for the nbinomial observations (1/overdispersion)")
nbinomial = Family("nbinomial"; link = LogLink(), aux = (E = 1.0,), hyperparameters = (size = nb_size,),
                   distribution = (μ, θ, aux) -> NegativeBinomial(θ.size, θ.size / (θ.size + aux.E * μ)))
```

    Family("nbinomial"; link = LogLink(), hyperparameters = (:size,), aux = (E = 1.0,))

On overdispersed counts simulated from the same design (size 3), its fit
under `INLACompat()` is close to the built-in family’s, but not bit for
bit. Both take R-INLA’s finite differences of the log-likelihood, but
the built-in family evaluates it in R-INLA’s own arithmetic (as R-INLA’s
C code computes it, with the C library’s functions), and the
re-expressed family in Julia’s (Distributions.jl’s `logpdf`). The
largest differences, in units of the built-in fit’s posterior standard
deviations (absolute ones for the marginal likelihood, DIC and WAIC):

``` julia
using Random
rng = Xoshiro(2026)
μ = exp.(1.2 .+ 0.4 .* counts.x .- 0.5 .* counts.z)
overdispersed = DataFrame(y = [rand(rng, NegativeBinomial(3, 3 / (3 + m))) for m in μ], x = counts.x, z = counts.z,
                          g = counts.g)
compat = (cmin = 0, numerics = INLACompat(), dic = true, waic = true)
builtin = inla(formula, overdispersed; family = NegativeBinomial(), compat...)
refit = inla(formula, overdispersed; family = nbinomial, compat...)
largest(a, b, columns) = maximum(maximum(abs.(a[!, c] .- b[!, c]) ./ b.sd) for c in columns)
summaries = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant")
(fixed = largest(refit.summary_fixed, builtin.summary_fixed, summaries),
 hyperparameters = largest(refit.summary_hyperpar, builtin.summary_hyperpar, summaries),
 random = largest(refit.summary_random["g"], builtin.summary_random["g"], summaries),
 mlik = abs(refit.mlik.integration - builtin.mlik.integration), dic = abs(refit.dic.dic - builtin.dic.dic),
 waic = abs(refit.waic.waic - builtin.waic.waic))
```

    (fixed = 4.146915304521182e-7, hyperparameters = 2.54776699827341e-5, random = 2.293357666276713e-6, mlik = 9.99398707790533e-7, dic = 1.0305911928298883e-6, waic = 1.4118825220066356e-6)

R-INLA’s finite differences and optimiser amplify the last-bit
differences of the log-likelihoods, as for the COM-Poisson above, here
to 3e-5 posterior standard deviations (the hyperparameter). A family’s
`compat` functions can give R-INLA’s arithmetic instead (see above).

Under exact numerics the built-in family has hand-written η-derivatives,
while the family’s come from ForwardDiff. They differ in the last bits,
so the fits agree to machine precision, except for the posterior modes,
which a search finds to about $10^{-8}$:

``` julia
builtin_exact = inla(formula, overdispersed; family = NegativeBinomial(), cmin = 0)
refit_exact = inla(formula, overdispersed; family = nbinomial, cmin = 0)
(fixed = largest(refit_exact.summary_fixed, builtin_exact.summary_fixed, summaries),
 hyperparameters = largest(refit_exact.summary_hyperpar, builtin_exact.summary_hyperpar, summaries),
 modes = largest(refit_exact.summary_fixed, builtin_exact.summary_fixed, ("mode",)),
 mlik = abs(refit_exact.mlik.integration - builtin_exact.mlik.integration))
```

    (fixed = 3.090720211677536e-13, hyperparameters = 1.319931753378848e-10, modes = 8.873726486005482e-9, mlik = 4.092726157978177e-12)

Giving the family the built-in’s derivatives,
`derivatives = (y, η, θ, aux) -> ...`, makes the exact fits identical
too. The package’s tests (`test/frontend/test_family_parity.jl`)
re-express the Poisson with an exposure, the negative binomial, gamma,
beta, Weibull survival with censoring, the zero-inflated Poisson and the
Student-t in this way, and compare them with the built-in families and
with R-INLA’s results.
