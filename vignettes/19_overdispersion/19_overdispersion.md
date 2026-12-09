# Overdispersed counts
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The negative binomial model](#the-negative-binomial-model)
  - [The dispersion parameters](#the-dispersion-parameters)
- [Comparing the models](#comparing-the-models)
- [The negative binomial as a Poisson-gamma
  mixture](#the-negative-binomial-as-a-poisson-gamma-mixture)
- [A PC prior for the size](#a-pc-prior-for-the-size)
- [Salmonella: overdispersion in a
  dose–response](#salmonella-overdispersion-in-a-doseresponse)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

The variance of a Poisson count equals its mean. Counts often vary more
than that, because the units differ in ways that the covariates do not
capture: they are **overdispersed**. A Poisson model of overdispersed
counts understates the uncertainty of its coefficients, and predicts too
few zeros and too few large counts. The usual remedies replace the
Poisson by a distribution with an extra dispersion parameter, or add a
random effect to each observation’s linear predictor (Wang et al. 2018,
ch. 4). With mean $\mu_i = \exp(\eta_i)$ and
$\eta_i = \mathbf{x}_i^\top \boldsymbol\beta$:

| Model | Julia (R-INLA) | Variance |
|:---|:---|:---|
| Poisson | `Poisson()` (`poisson`) | $\mu$ |
| negative binomial, size $n$ | `NegativeBinomial()` (`nbinomial`) | $\mu (1 + \mu/n)$ |
| Poisson mixed over a gamma effect with mean 1 and variance $1/\tau$ | `Mix(Poisson(), :loggamma)` (`control.mix`) | $\mu (1 + \mu/\tau)$ |
| generalised Poisson, dispersion $\phi$ | `GeneralizedPoisson()` (`gpoisson`) | $\mu (1 + \phi)^2$ |
| gamma-count, shape $\alpha$ | `GammaCount()` (`gammacount`) | overdispersed for $\alpha < 1$ |
| Poisson with an observation-level effect $u_i \sim N(0, \sigma^2)$ | `Poisson()` with `f(obs, IID())` | $\mu + \mu^2 (e^{\sigma^2} - 1)$ |

The negative binomial is a Poisson whose mean is multiplied by a gamma
random variable for each observation, the generalised Poisson (Consul
and Jain 1973) has a variance proportional to the mean, and the
gamma-count model (Winkelmann 1995) counts events whose waiting times
are gamma distributed, which can also be underdispersed ($\alpha > 1$).
The vignette follows Wang et al. (2018, ch. 4), whose horseshoe crab
data come from Brockmann (1996), and the overdispersed dose–response of
Breslow (1984), an example of WinBUGS (Lunn et al. 2000). The models are
fitted with integrated nested Laplace approximations (INLA, Rue et al.
2009) in IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia
(Bezanson et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with
figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/19_overdispersion.qmd) fits the same models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
```

## Data

Female horseshoe crabs come ashore to spawn with an attached male, and
other males, the satellites, cluster around some of them (Brockmann
1996). The data record the number of satellites of 173 females, with the
female’s colour (`color`, 1 light to 4 dark), the condition of her spine
(`spine`, 1 both good to 3 both worn or broken), the width of her
carapace (cm) and her weight (kg). They are distributed with R’s brinla
package (Faraway et al. 2023), the package of Wang et al. (2018), under
the GNU General Public License, so they are not part of this repository:
the [R vignette](R/19_overdispersion.qmd) writes them to the CSV file
read here (render it first), naming the width and the weight correctly,
which brinla’s columns `WEIGHT` and `WIDTH` swap. The model of Wang et
al. (2018, ch. 4) uses brinla’s `WIDTH`, the weight.

``` julia
crab = CSV.read("crab.csv", DataFrame)
crab.color = string.(crab.color)
crab.spine = string.(crab.spine)
first(crab, 6)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | color  | spine  |   width |  weight | satellites |
|----:|:-------|:-------|--------:|--------:|-----------:|
|     | String | String | Float64 | Float64 |      Int64 |
|   1 | 2      | 3      |    28.3 |    3.05 |          8 |
|   2 | 3      | 3      |    26.0 |     2.6 |          4 |
|   3 | 3      | 3      |    25.6 |    2.15 |          0 |
|   4 | 4      | 2      |    21.0 |    1.85 |          0 |
|   5 | 2      | 3      |    29.0 |     3.0 |          1 |
|   6 | 1      | 2      |    25.0 |     2.3 |          3 |

</div>

``` julia
(mean = mean(crab.satellites), variance = var(crab.satellites), zeros = count(==(0), crab.satellites))
```

    (mean = 2.9190751445086707, variance = 9.912017744320474, zeros = 62)

The variance of the counts is more than three times their mean, and 62
of the 173 females have no satellites at all.

## The model

The models share the linear predictor of Wang et al. (2018, ch. 4):

$$\log \mu_i = \beta_0 + \beta_{\text{color}(i)} + \beta_{\text{spine}(i)} + \beta_w\, \text{weight}_i,$$

with treatment contrasts for colour and spine, as string columns get.
The fixed effects have the package’s default priors, R-INLA’s, and each
dispersion parameter its default prior: a penalised complexity (PC)
prior (Simpson et al. 2017) for the negative binomial’s size, discussed
below, and for the gamma-count’s shape and the mixture’s precision.

## Fitting the models

`waic` and `cpo` ask for WAIC and the conditional predictive ordinates
(CPOs) used to compare the models below. `Mix` mixes a likelihood over a
per-observation random effect (R-INLA’s `control.mix`); the
observation-level effect is an `IID` effect indexed by the observation.

``` julia
crab.obs = 1:nrow(crab)
formula = @inlaformula(satellites ~ 1 + color + spine + weight)
formula_iid = @inlaformula(satellites ~ 1 + color + spine + weight + f(obs, IID()))
criteria = (waic = true, cpo = true)
fits = [
    "Poisson" => inla(formula, crab; family = Poisson(), criteria...),
    "negative binomial" => inla(formula, crab; family = NegativeBinomial(), criteria...),
    "Poisson-gamma mixture" => inla(formula, crab; family = Mix(Poisson(), :loggamma), criteria...),
    "generalised Poisson" => inla(formula, crab; family = GeneralizedPoisson(), criteria...),
    "gamma-count" => inla(formula, crab; family = GammaCount(), criteria...),
    "observation-level effect" => inla(formula_iid, crab; family = Poisson(), criteria...)]
fit_nb = last(fits[2])
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name         mean        sd        0.025quant  0.5quant    0.975quant   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -0.30944    0.575626   -1.44092   -0.309061     0.819913   ⋯
       2 │ color2       -0.340467   0.378511   -1.08566   -0.339822     0.401072
       3 │ color3       -0.611503   0.414565   -1.42752   -0.610824     0.200662
       4 │ color4       -0.589079   0.47334    -1.51956   -0.588722     0.339385
       5 │ spine2       -0.23431    0.379172   -0.978898  -0.234202     0.509677   ⋯
       6 │ spine3        0.0334624  0.244328   -0.446802   0.0336475    0.512677
       7 │ weight        0.701663   0.17744     0.354692   0.701132     1.05163
                                                                   2 columns omitted

    Hyperparameters:
     Row │ name                               mean     sd        0.025quant  0.5qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ size for the nbinomial observati…  1.02262  0.186153    0.712953   1.00 ⋯
                                                                   3 columns omitted

    log marginal likelihood: -409.88761320126326 (integration), -409.890531467941 (Gaussian)
    WAIC: 761.7811957848553 (effective parameters 7.879207044628969)

## Results

### The negative binomial model

``` julia
fit_nb.summary_fixed
```

<div><div style = "float: left;"><span>7×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.30944 | 0.575626 | -1.44092 | -0.309061 | 0.819913 | -0.308279 | 6.38194e-5 |
| 2 | color2 | -0.340467 | 0.378511 | -1.08566 | -0.339822 | 0.401072 | -0.338541 | 7.47681e-5 |
| 3 | color3 | -0.611503 | 0.414565 | -1.42752 | -0.610824 | 0.200662 | -0.609472 | 6.77908e-5 |
| 4 | color4 | -0.589079 | 0.47334 | -1.51956 | -0.588722 | 0.339385 | -0.588011 | 5.96256e-5 |
| 5 | spine2 | -0.23431 | 0.379172 | -0.978898 | -0.234202 | 0.509677 | -0.23398 | 3.86307e-5 |
| 6 | spine3 | 0.0334624 | 0.244328 | -0.446802 | 0.0336475 | 0.512677 | 0.0340155 | 5.54548e-5 |
| 7 | weight | 0.701663 | 0.17744 | 0.354692 | 0.701132 | 1.05163 | 0.700068 | 9.03955e-5 |

</div>

A female heavier by 1 kg has about twice as many satellites, a factor of
about $e^{0.70} \approx 2.0$; darker females have fewer, but the
intervals of colour and spine include zero. The size $n$ is about 1, so
the variance is about $\mu + \mu^2$: far more than the Poisson’s.

### The dispersion parameters

Each model’s dispersion parameter, with its posterior mean and 95%
credible interval:

``` julia
dispersion = reduce(vcat, [DataFrame(model = name, parameter = fit.summary_hyperpar.name,
                                     mean = fit.summary_hyperpar.mean, lower = fit.summary_hyperpar[!, "0.025quant"],
                                     upper = fit.summary_hyperpar[!, "0.975quant"]) for (name, fit) in fits[2:end]])
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | parameter | mean | lower | upper |
|---:|:---|:---|---:|---:|---:|
|  | String | String | Float64 | Float64 | Float64 |
| 1 | negative binomial | size for the nbinomial observations (1/overdispersion) | 1.02262 | 0.712953 | 1.43971 |
| 2 | Poisson-gamma mixture | Precision for the LogGamma mix | 0.979656 | 0.681681 | 1.38033 |
| 3 | generalised Poisson | Overdispersion for gpoisson | 1.0992 | 0.772771 | 1.53639 |
| 4 | gamma-count | Alpha parameter for Gammacount observations | 0.131211 | 0.0580601 | 0.217753 |
| 5 | observation-level effect | Precision for obs | 1.02344 | 0.654303 | 1.53049 |

</div>

The Poisson-gamma mixture’s precision is close to the negative
binomial’s size, as it should be (see below), though their default
priors differ. The generalised Poisson’s dispersion, about 1.1, makes
the variance about $4.4\mu$; the gamma-count’s shape, about 0.13, is far
below 1; and the observation-level effects have a precision of about 1,
a standard deviation of about 1 on the log scale.

## Comparing the models

The log marginal likelihood, WAIC (Watanabe 2010; Gelman et al. 2014)
and the logarithmic score of the CPOs,
$-\sum_i \log \pi(y_i \mid \mathbf{y}_{-i})$ (Held et al. 2010), with
the number of CPOs that the fit flags as unreliable; smaller WAIC and
scores are better:

``` julia
criteria_table(fits) = DataFrame(model = first.(fits), mlik = [fit.mlik.integration for (_, fit) in fits],
                                 WAIC = [fit.waic.waic for (_, fit) in fits],
                                 p_WAIC = [fit.waic.p_eff for (_, fit) in fits],
                                 log_score = [-sum(log, fit.cpo.cpo) for (_, fit) in fits],
                                 failures = [count(>(0), fit.cpo.failure) for (_, fit) in fits])
criteria_table(fits)
```

<div><div style = "float: left;"><span>6×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                    |     mlik |    WAIC |  p_WAIC | log_score | failures |
|----:|:-------------------------|---------:|--------:|--------:|----------:|---------:|
|     | String                   |  Float64 | Float64 | Float64 |   Float64 |    Int64 |
|   1 | Poisson                  | -487.756 | 935.778 | 22.3303 |   468.428 |        0 |
|   2 | negative binomial        | -409.888 | 761.781 | 7.87921 |   381.027 |        0 |
|   3 | Poisson-gamma mixture    | -407.868 | 761.579 | 7.71222 |   380.926 |        0 |
|   4 | generalised Poisson      | -400.104 | 752.268 | 9.40498 |   376.374 |        1 |
|   5 | gamma-count              | -406.923 | 763.436 | 9.01211 |   382.043 |      129 |
|   6 | observation-level effect | -419.325 | 694.565 | 90.3997 |   382.109 |      173 |

</div>

The default numerics flag 129 of the gamma-count model’s CPOs, one of
the generalised Poisson’s and all 173 of the observation-level effect’s:
computed from the fit to all the data, they are poor approximations
here, and the fit takes instead the leave-one-out CPOs of its Gaussian
approximation, those of GCPO for groups of one observation (see [model
criteria](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/inla/#Model-criteria)).
`refit_cpo` (R-INLA’s `inla.cpo`) refits the model without each flagged
observation and replaces them:

``` julia
for k in 4:6
    fits[k] = first(fits[k]) => refit_cpo(last(fits[k]))
end
criteria_table(fits)[4:6, :]
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                    |     mlik |    WAIC |  p_WAIC | log_score | failures |
|----:|:-------------------------|---------:|--------:|--------:|----------:|---------:|
|     | String                   |  Float64 | Float64 | Float64 |   Float64 |    Int64 |
|   1 | generalised Poisson      | -400.104 | 752.268 | 9.40498 |   376.373 |        0 |
|   2 | gamma-count              | -406.923 | 763.436 | 9.01211 |   382.307 |        0 |
|   3 | observation-level effect | -419.325 | 694.565 | 90.3997 |   386.429 |        0 |

</div>

The refits change the logarithmic scores of the generalised Poisson and
gamma-count models by less than 0.3, but that of the observation-level
effect by 4.3.

Every overdispersed model beats the Poisson by far, by 68 to 88 in the
log marginal likelihood and, the observation-level effect apart, by
about 170 to 185 in WAIC. Among them the generalised Poisson is the best
by all three criteria, by about 7 to 10 in the marginal likelihood, 9 to
11 in WAIC and 4.5 to 6 in the logarithmic score; the negative binomial
and the mixture have nearly the same scores, and the gamma-count
slightly worse ones. The observation-level effect is not comparable on
WAIC: each count dominates its own effect, so its WAIC conditions on it.
Its CPOs, computed from the fit to all the data, all fail, but refits
give its logarithmic score, the worst of the overdispersed models’;
[vignette 09](../09_model_criteria/09_model_criteria.qmd) explains why.
Its marginal likelihood is the worst too.

<a href="#fig-frequencies" class="quarto-xref">Figure 1</a> compares the
numbers of females with each count of satellites with those the Poisson
and negative binomial models predict at the posterior means of the
$\mu_i$ (and the posterior median of the size): the Poisson predicts
about a quarter of the zeros observed, 15 of 62, too many small counts
and too few large ones; the negative binomial predicts about 48 zeros.

``` julia
counts = 0:15
μ_poisson = last(fits[1]).summary_fitted_values.mean
μ_nb = fit_nb.summary_fitted_values.mean
nb_size = fit_nb.summary_hyperpar[1, "0.5quant"]
frequencies = DataFrame(count = counts, observed = [count(==(k), crab.satellites) for k in counts],
                        Poisson = [sum(pdf.(Poisson.(μ_poisson), k)) for k in counts],
                        negative_binomial = [sum(pdf.(NegativeBinomial.(nb_size, nb_size ./ (nb_size .+ μ_nb)), k)) for k in counts])
bar(frequencies.count, frequencies.observed; color = :grey80, linecolor = :grey80, label = "",
    xlabel = "satellites", ylabel = "females")
scatter!(frequencies.count, frequencies.Poisson; color = :white, markerstrokecolor = :black, label = "Poisson")
scatter!(frequencies.count, frequencies.negative_binomial; markershape = :utriangle, color = :white,
         markerstrokecolor = :black, label = "negative binomial")
```

<div id="fig-frequencies">

![](19_overdispersion_files/figure-commonmark/fig-frequencies-output-1.svg)

Figure 1: Numbers of females with each count of satellites (bars), and
those predicted by the Poisson (circles) and negative binomial
(triangles) models.

</div>

``` julia
first(frequencies, 6)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | count | observed | Poisson | negative_binomial |
|----:|------:|---------:|--------:|------------------:|
|     | Int64 |    Int64 | Float64 |           Float64 |
|   1 |     0 |       62 | 15.1291 |           47.6263 |
|   2 |     1 |       16 | 31.9574 |           33.2064 |
|   3 |     2 |        9 | 37.1841 |            23.468 |
|   4 |     3 |       19 | 32.0718 |           16.8225 |
|   5 |     4 |       19 | 23.1336 |            12.226 |
|   6 |     5 |       15 | 14.8119 |           9.00261 |

</div>

## The negative binomial as a Poisson-gamma mixture

`Mix` mixes a likelihood over a random effect added to each
observation’s linear predictor, and integrates the effect out
numerically. With `:loggamma` the effect is the logarithm of a gamma
variable with mean 1 and precision $\tau$, so a Poisson becomes a
negative binomial with size $\tau$. With the negative binomial’s prior
for $\tau$, a PC prior with $\lambda = 7$ (`PCMGamma(7)`), the two fits
should agree but for the error of the numerical integration:

``` julia
mixture = inla(formula, crab; family = Mix(Poisson(), :loggamma; precision = PCMGamma(7)))
vcat(fit_nb.summary_hyperpar[:, [:name, :mean, :sd, Symbol("0.5quant")]],
     mixture.summary_hyperpar[:, [:name, :mean, :sd, Symbol("0.5quant")]])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.5quant |
|---:|:---|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 |
| 1 | size for the nbinomial observations (1/overdispersion) | 1.02262 | 0.186153 | 1.00383 |
| 2 | Precision for the LogGamma mix | 1.02262 | 0.186153 | 1.00383 |

</div>

``` julia
(fixed_effects = maximum(abs.(mixture.summary_fixed.mean .- fit_nb.summary_fixed.mean) ./ fit_nb.summary_fixed.sd),
 mlik = mixture.mlik.integration - fit_nb.mlik.integration)
```

    (fixed_effects = 5.751206496722603e-8, mlik = -1.099351720768027e-9)

The error is small here: the precision’s posterior is the size’s, the
fixed effects agree to within 1e-7 posterior standard deviations, and
the log marginal likelihoods to 1e-8. R-INLA’s quadrature of the mixture
is coarser: in the R vignette the fixed effects differ by up to 0.016
posterior standard deviations, and the precision’s posterior mean is
1.016 against the size’s 1.023.

Unlike an observation-level `IID` effect, the mixture keeps the effect
inside the likelihood, so its CPOs and WAIC are those of an ordinary
likelihood.

## A PC prior for the size

The default prior for the negative binomial’s size $n$ is R-INLA’s PC
prior `pc.mgamma` (`PCMGamma`) (Simpson et al. 2017). Its base model is
the Poisson, $a = 1/n = 0$, where $a$ is the variance of the gamma
mixing effect; the prior penalises the distance from it at rate
$\lambda$, 7 by default. `UserScale(PCGamma(7))` is its distribution for
$a$: half its mass is below 0.01, and 95% below 0.18.

``` julia
prior_a = UserScale(PCGamma(7))
quantile.(prior_a, [0.5, 0.95])
```

    2-element Vector{Float64}:
     0.009789192321344368
     0.17789336819608803

The data overrule it
(<a href="#fig-overdispersion" class="quarto-xref">Figure 2</a>): the
posterior of $a$ lies around 1, in the prior’s far tail. Yet the prior
still pulls a little towards the Poisson: with $\lambda = 1$, a prior
much less sure of the Poisson, the posterior of the size moves from
about 1.02 to about 0.91, about half a posterior standard deviation:

``` julia
weak = inla(formula, crab; family = Likelihood(NegativeBinomial(); size = PCMGamma(1)))
vcat(fit_nb.summary_hyperpar[:, [:mean, Symbol("0.025quant"), Symbol("0.975quant")]],
     weak.summary_hyperpar[:, [:mean, Symbol("0.025quant"), Symbol("0.975quant")]])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     mean | 0.025quant | 0.975quant |
|----:|---------:|-----------:|-----------:|
|     |  Float64 |    Float64 |    Float64 |
|   1 |  1.02262 |   0.712953 |    1.43971 |
|   2 | 0.906231 |   0.627915 |     1.2795 |

</div>

``` julia
a = range(0.01, 2.5; length = 300)
internal = fit_nb.internal_marginals_hyperpar["log size for the nbinomial observations (1/overdispersion)"]
plot(a, pdf.(Ref(internal), -log.(a)) ./ a; color = :black, label = "posterior", xlabel = "overdispersion a = 1/n",
     ylabel = "density", size = (600, 300))
plot!(a, pdf.(prior_a, a); color = :black, linestyle = :dash, label = "prior")
```

<div id="fig-overdispersion">

![](19_overdispersion_files/figure-commonmark/fig-overdispersion-output-1.svg)

Figure 2: Posterior (solid) and PC prior with $\lambda = 7$ (dashed) of
the overdispersion $a = 1/n$ of the negative binomial model.

</div>

## Salmonella: overdispersion in a dose–response

Breslow (1984) analysed the numbers of revertant colonies of salmonella
on three plates at each of six doses of quinoline (µg per plate), with
the dose–response
$\log \mu_i = \alpha + \beta \log(\text{dose}_i + 10) + \gamma\, \text{dose}_i / 1000$,
and found the counts overdispersed. WinBUGS’s version adds an
observation-level effect (Lunn et al. 2000). R-INLA’s `Salm` has the
data, which `export_data.R` writes with $\log(\text{dose} + 10)$
(`ldose`):

``` julia
salm = CSV.read("salm.csv", DataFrame)
salm.dose1000 = salm.dose ./ 1000
salm_formula = @inlaformula(y ~ 1 + ldose + dose1000)
salm_fits = [
    "Poisson" => inla(salm_formula, salm; family = Poisson()),
    "negative binomial" => inla(salm_formula, salm; family = NegativeBinomial()),
    "observation-level effect" => inla(@inlaformula(y ~ 1 + ldose + dose1000 + f(rand, IID())), salm;
                                       family = Poisson())]
DataFrame([(model = name, beta = fit.summary_fixed.mean[2], beta_sd = fit.summary_fixed.sd[2],
            gamma = fit.summary_fixed.mean[3], gamma_sd = fit.summary_fixed.sd[3], mlik = fit.mlik.integration)
           for (name, fit) in salm_fits])
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                    |     beta |   beta_sd |     gamma | gamma_sd |     mlik |
|----:|:-------------------------|---------:|----------:|----------:|---------:|---------:|
|     | String                   |  Float64 |   Float64 |   Float64 |  Float64 |  Float64 |
|   1 | Poisson                  | 0.320972 |     0.057 |   -1.0203 | 0.245211 | -82.1867 |
|   2 | negative binomial        | 0.312556 | 0.0937108 | -0.976883 | 0.413177 | -77.0589 |
|   3 | observation-level effect | 0.314355 | 0.0880578 |  -0.98713 |   0.3877 | -81.8194 |

</div>

Both overdispersed models give $\beta$ and $\gamma$ posterior standard
deviations about 1.5 to 1.7 times the Poisson’s, with similar means:
ignoring the overdispersion would overstate how precisely the
dose–response is known. The negative binomial’s log marginal likelihood
is about 5 above the Poisson’s, the observation-level effect’s only
about 0.4.

## Comparison with R-INLA

The [R vignette](R/19_overdispersion.qmd) fits the models with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here they are also fitted with
`INLACompat()`, which reproduces R-INLA’s approximations and needs the
companion package INLACompatGPL (Frost 2026a); the generalised Poisson
model:

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_gp = last(fits[4])
fit_gp_compat = inla(formula, crab; family = GeneralizedPoisson(), criteria..., numerics = INLACompat())
comparison_table(fit_gp, fit_gp_compat, "gpoisson")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.36388 (0.4436) | -0.36384 (0.4437) | -0.3627 (0.4415) | -0.36384 (0.4437) |
| color2 | -0.26224 (0.297) | -0.26224 (0.297) | -0.26183 (0.2964) | -0.26224 (0.297) |
| color3 | -0.50853 (0.3427) | -0.50852 (0.3427) | -0.50793 (0.3421) | -0.50852 (0.3427) |
| color4 | -1.1729 (0.4615) | -1.1729 (0.4615) | -1.1661 (0.4497) | -1.1729 (0.4615) |
| spine2 | -0.10188 (0.3785) | -0.10188 (0.3786) | -0.10235 (0.3775) | -0.10188 (0.3786) |
| spine3 | 0.21302 (0.2154) | 0.21302 (0.2154) | 0.21268 (0.2136) | 0.21302 (0.2154) |
| weight | 0.64288 (0.1201) | 0.64287 (0.1201) | 0.64277 (0.1193) | 0.64287 (0.1201) |
| Overdispersion for gpoisson | 1.0992 (0.1954) | 1.0993 (0.1954) | 1.1024 (0.196) | 1.0993 (0.1954) |
| log marginal likelihood | -400.10 | -399.72 | -399.78 | -399.72 |

`INLACompat()` reproduces the forked build’s fits bit for bit, this one
and the other ten, WAIC included. The official build differs from the
forked one by up to 0.026 posterior standard deviations in this fit,
through a fix that the R vignette’s section “Official and forked R-INLA”
names. The default numerics differ from R-INLA by less than 0.003
posterior standard deviations here, as in the Poisson, negative binomial
and observation-level fits of the crab data; by up to 0.07 in the
mixtures, whose integral R-INLA computes less accurately, and 0.1 in the
gamma-count model. In the salmonella fits the upper quantiles of the
dispersion parameters, whose posteriors have long upper tails, differ by
up to 1.1. The default numerics’ log marginal likelihoods are 0.35 to
0.41 below R-INLA’s, as R-INLA’s estimate includes an offset that
depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the horseshoe crab data, written by the R vignette from R’s
    brinla package with the width and weight named correctly.
2.  Fitted Poisson, negative binomial, Poisson-gamma mixture,
    generalised Poisson, gamma-count and observation-level effect models
    to the numbers of satellites.
3.  Compared them by marginal likelihood, WAIC and CPOs, refitting the
    models for their unreliable CPOs, and by the frequencies of the
    counts they predict.
4.  Showed that `Mix` with a log-gamma effect reproduces the negative
    binomial, and looked at the PC prior of its size.
5.  Fitted the overdispersed dose–response of the salmonella assay.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-breslow1984extra" class="csl-entry">

Breslow, N. E. 1984. “Extra-Poisson Variation in Log-Linear Models.”
*Applied Statistics* 33 (1): 38–44. <https://doi.org/10.2307/2347661>.

</div>

<div id="ref-brockmann1996satellite" class="csl-entry">

Brockmann, H. Jane. 1996. “Satellite Male Groups in Horseshoe Crabs,
Limulus Polyphemus.” *Ethology* 102 (1): 1–21.
<https://doi.org/10.1111/j.1439-0310.1996.tb01099.x>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-consul1973generalization" class="csl-entry">

Consul, P. C., and G. C. Jain. 1973. “A Generalization of the Poisson
Distribution.” *Technometrics* 15 (4): 791–99.
<https://doi.org/10.1080/00401706.1973.10489112>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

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

<div id="ref-gelman2014understanding" class="csl-entry">

Gelman, Andrew, Jessica Hwang, and Aki Vehtari. 2014. “Understanding
Predictive Information Criteria for Bayesian Models.” *Statistics and
Computing* 24 (6): 997–1016.
<https://doi.org/10.1007/s11222-013-9416-2>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

</div>

<div id="ref-lunn2000winbugs" class="csl-entry">

Lunn, David J., Andrew Thomas, Nicky Best, and David Spiegelhalter.
2000. “WinBUGS - a Bayesian Modelling Framework: Concepts, Structure,
and Extensibility.” *Statistics and Computing* 10 (4): 325–37.
<https://doi.org/10.1023/A:1008929526011>.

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

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

</div>

<div id="ref-watanabe2010asymptotic" class="csl-entry">

Watanabe, Sumio. 2010. “Asymptotic Equivalence of Bayes Cross Validation
and Widely Applicable Information Criterion in Singular Learning
Theory.” *Journal of Machine Learning Research* 11 (116): 3571–94.
<https://jmlr.org/papers/v11/watanabe10a.html>.

</div>

<div id="ref-winkelmann1995duration" class="csl-entry">

Winkelmann, Rainer. 1995. “Duration Dependence and Dispersion in
Count-Data Models.” *Journal of Business & Economic Statistics* 13 (4):
467–74. <https://doi.org/10.1080/07350015.1995.10524620>.

</div>

</div>
