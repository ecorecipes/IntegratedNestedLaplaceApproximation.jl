# Marginal likelihood, DIC, WAIC, CPO and PIT
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [Random effects](#random-effects)
  - [Fitted values](#fitted-values)
- [The criteria](#the-criteria)
- [Refitting the CPOs](#refitting-the-cpos)
- [Calibration](#calibration)
- [Comparing models](#comparing-models)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A fitted model should be checked, and compared with other candidate
models. INLA computes the usual Bayesian criteria for both as
by-products of the fit (Held et al. 2010; Gómez-Rubio 2020, sec. 2.4):

| Criterion | Definition | Use |
|:---|:---|:---|
| marginal likelihood | $\pi(y)$, the probability of the data under the model | Bayes factors, posterior model probabilities |
| DIC | $D(\bar x, \hat\theta) + 2 p_D$, with $p_D = \overline{D} - D(\bar x, \hat\theta)$ | model choice: fit penalised by the effective number of parameters (Spiegelhalter et al. 2002) |
| WAIC | $-2 \sum_i \log E[\pi(y_i \mid x, \theta)] + 2 p_W$ | model choice, an approximation to leave-one-out cross-validation (Watanabe 2010; Gelman et al. 2014) |
| CPO | $\pi(y_i \mid y_{-i})$, the predictive density of $y_i$ given the other data | outliers, and the logarithmic score $-\sum_i \log \text{CPO}_i$ (Gneiting and Raftery 2007) |
| PIT | $P(Y_i \le y_i \mid y_{-i})$ | calibration: uniform for a well-calibrated model (Czado et al. 2009) |

Here $D = -2 \sum_i \log \pi(y_i \mid x, \theta)$ is the deviance, a bar
denotes a posterior mean, $\hat\theta$ is the posterior mode of the
hyperparameters, and $p_W$ is the sum over the observations of the
posterior variances of $\log \pi(y_i \mid x, \theta)$. DIC, WAIC and the
logarithmic score are smaller for better models.

The vignette follows Gómez-Rubio (2020, sec. 2.4), whose example is the
sudden infant deaths in the counties of North Carolina (Symons et al.
1983), and the “Epil” example of the BUGS examples (Lunn et al. 2000):
counts of epileptic seizures (Thall and Vail 1990), with the checks of
Held et al. (2010). It fits the models with
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package that implements INLA (Rue et al. 2009), and draws
the figures with Plots.jl (Christ et al. 2023). The [R
vignette](R/09_model_criteria.qmd) fits the same models with R-INLA (Rue
et al. 2026) in R (R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
```

## Data

The epilepsy data have a row for each of 59 patients at each of 4
visits: the number of seizures `y` in the two weeks before the visit,
the treatment, the baseline count, the age, the visit, the patient `Ind`
and the observation `rand`, with the centred covariates of R-INLA’s
version of the example (`ClBase4`, `CTrt`, `CBT`, `ClAge`, `CV4`; see
the [posterior marginals
vignette](../04_posterior_marginals/04_posterior_marginals.qmd)):

``` julia
epil = CSV.read("epil.csv", DataFrame)
first(epil, 5)
```

<div><div style = "float: left;"><span>5×12 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | y | Trt | Base | Age | V4 | rand | Ind | CTrt | ClBase4 | CV4 | ClAge | CBT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Int64 | Int64 | Int64 | Int64 | Int64 | Int64 | Int64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | 5 | 0 | 11 | 31 | 0 | 1 | 1 | -0.525424 | -0.756354 | -0.25 | 0.114204 | -0.0194524 |
| 2 | 3 | 0 | 11 | 31 | 0 | 2 | 1 | -0.525424 | -0.756354 | -0.25 | 0.114204 | -0.0194524 |
| 3 | 3 | 0 | 11 | 31 | 0 | 3 | 1 | -0.525424 | -0.756354 | -0.25 | 0.114204 | -0.0194524 |
| 4 | 3 | 0 | 11 | 31 | 1 | 4 | 1 | -0.525424 | -0.756354 | 0.75 | 0.114204 | -0.0194524 |
| 5 | 3 | 0 | 11 | 30 | 0 | 5 | 2 | -0.525424 | -0.756354 | -0.25 | 0.0814139 | -0.0194524 |

</div>

The SIDS data have a row for each of North Carolina’s 100 counties: the
births in 1974–78, the sudden infant deaths among them, the non-white
births, their proportion `nonwhite_prop`, and the expected deaths, the
births times the state’s rate (Symons et al. 1983; Cressie and Chan
1989; Bivand et al. 2026):

``` julia
sids = CSV.read("sids.csv", DataFrame)
first(sids, 5)
```

<div><div style = "float: left;"><span>5×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | county      |    id | births | deaths | nonwhite | nonwhite_prop | expected |
|----:|:------------|------:|-------:|-------:|---------:|--------------:|---------:|
|     | DataStri…   | Int64 |  Int64 |  Int64 |    Int64 |       Float64 |  Float64 |
|   1 | Ashe        |  1825 |   1091 |      1 |       10 |     0.0091659 |   2.2054 |
|   2 | Alleghany   |  1827 |    487 |      0 |       10 |     0.0205339 | 0.984444 |
|   3 | Surry       |  1828 |   3188 |      5 |      208 |     0.0652447 |  6.44437 |
|   4 | Currituck   |  1831 |    508 |      1 |      123 |      0.242126 |  1.02689 |
|   5 | Northampton |  1832 |   1421 |      9 |     1066 |      0.750176 |  2.87247 |

</div>

## The model

The seizure counts are Poisson with a log-linear rate, a random effect
of the patient $b_j$ and, for overdispersion, one of the observation
$e_{jk}$:

$$y_{jk} \sim \text{Poisson}(\mu_{jk}), \qquad
\log \mu_{jk} = x_{jk}^\top \beta + b_j + e_{jk},$$

both iid with PC priors on their standard deviations,
$P(\sigma > 1) = 0.01$ (Simpson et al. 2017). The criteria compare it
with two simpler models: without the observation effect, and with a
negative binomial likelihood in its place, whose overdispersion is a
parameter of the likelihood. `dic`, `waic`, `cpo` and `po` ask for the
criteria (R-INLA’s `control.compute`); `po` gives the predictive
ordinates $\pi(y_i \mid y)$:

``` julia
effect = IID(; precision = PCPrecision(1, 0.01))
fixed = @inlaformula(y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, effect))
full = @inlaformula(y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, effect) + f(rand, effect))
criteria = (dic = true, waic = true, cpo = true, po = true)
```

    (dic = true, waic = true, cpo = true, po = true)

## Fitting the model

``` julia
fit = inla(full, epil; family = Poisson(), criteria...)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean       sd         0.025quant  0.5quant   0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   1.5744    0.0764859   1.42214     1.57506    1.72287      ⋯
       2 │ ClBase4       0.880911  0.135429    0.614291    0.880996   1.14707
       3 │ CTrt         -0.335096  0.152483   -0.636506   -0.334541  -0.0368304  -
       4 │ CBT           0.351297  0.209394   -0.0602481   0.351223   0.763298
       5 │ ClAge         0.486387  0.357698   -0.220114    0.487489   1.1867       ⋯
       6 │ CV4          -0.103962  0.0858508  -0.271729   -0.104207   0.0651905  -
                                                                   2 columns omitted

    Random effect Ind: 59 nodes

    Random effect rand: 236 nodes

    Hyperparameters:
     Row │ name                mean     sd       0.025quant  0.5quant  0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for Ind   4.49181  1.24468     2.5571    4.32167     7.39306  ⋯
       2 │ Precision for rand  8.20258  1.97984     5.02587   7.96347    12.7351
                                                                    1 column omitted

    log marginal likelihood: -658.3121909957703 (integration), -658.3275145358243 (Gaussian)
    DIC: 1162.4966541799927 (effective parameters 121.6505529799116)
    WAIC: 1154.8680998648645 (effective parameters 86.7815872490766)

## Results

### Fixed effects

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 1.5744 | 0.0764859 | 1.42214 | 1.57506 | 1.72287 | 1.57637 | 0.000390474 |
| 2 | ClBase4 | 0.880911 | 0.135429 | 0.614291 | 0.880996 | 1.14707 | 0.881177 | 0.000237863 |
| 3 | CTrt | -0.335096 | 0.152483 | -0.636506 | -0.334541 | -0.0368304 | -0.33346 | 0.000237938 |
| 4 | CBT | 0.351297 | 0.209394 | -0.0602481 | 0.351223 | 0.763298 | 0.351107 | 0.000205249 |
| 5 | ClAge | 0.486387 | 0.357698 | -0.220114 | 0.487489 | 1.1867 | 0.489685 | 0.000231655 |
| 6 | CV4 | -0.103962 | 0.0858508 | -0.271729 | -0.104207 | 0.0651905 | -0.1047 | 4.72364e-5 |

</div>

### Hyperparameters

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name               |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:-------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String             | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for Ind  | 4.49181 | 1.24468 |     2.5571 |  4.32167 |    7.39306 | 4.00012 |
|   2 | Precision for rand | 8.20258 | 1.97984 |    5.02587 |  7.96347 |    12.7351 | 7.50261 |

</div>

### Random effects

The patient effects have a larger standard deviation than the
observation effects; the first patients’:

``` julia
first(fit.summary_random["Ind"], 5)
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | ID | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Int64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | 1 | 0.081013 | 0.289012 | -0.484578 | 0.0804162 | 0.649959 | 0.079207 | 4.43517e-5 |
| 2 | 2 | 0.0476619 | 0.288493 | -0.517583 | 0.0473066 | 0.614902 | 0.0465851 | 3.57933e-5 |
| 3 | 3 | 0.274984 | 0.325074 | -0.358401 | 0.273211 | 0.918228 | 0.26955 | 0.000137873 |
| 4 | 4 | 0.12234 | 0.30846 | -0.480833 | 0.121431 | 0.730586 | 0.119571 | 8.03843e-5 |
| 5 | 5 | 0.0128562 | 0.261953 | -0.501276 | 0.0126962 | 0.527886 | 0.0123725 | 8.88884e-5 |

</div>

### Fitted values

``` julia
first(fit.summary_fitted_values, 4)
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                 |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:---------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String               | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | fitted.Predictor.001 | 4.18679 |  1.4779 |    2.02218 |  3.94669 |    7.73273 | 3.51081 |
|   2 | fitted.Predictor.002 | 3.53521 | 1.29302 |     1.6546 |  3.32138 |    6.64685 | 2.93496 |
|   3 | fitted.Predictor.003 | 3.53521 | 1.29302 |     1.6546 |  3.32138 |    6.64685 | 2.93496 |
|   4 | fitted.Predictor.004 | 3.27095 | 1.22396 |    1.50594 |   3.0641 |    6.22754 | 2.69221 |

</div>

## The criteria

The log marginal likelihood, DIC with its effective number of parameters
$p_D$, and WAIC with its $p_W$:

``` julia
(mlik = fit.mlik.integration, DIC = fit.dic.dic, p_D = fit.dic.p_eff, WAIC = fit.waic.waic, p_W = fit.waic.p_eff)
```

    (mlik = -658.3121909957703, DIC = 1162.4966541799927, p_D = 121.6505529799116, WAIC = 1154.8680998648645, p_W = 86.7815872490766)

The model has 6 fixed effects, 59 patient effects and 236 observation
effects, but the data determine far fewer: $p_D$ is about 122 and $p_W$
about 87. On their own the criteria say little; they compare models of
the same data (below).

The CPO of each observation is its predictive density given the others.
The smallest flag observations that the model predicts badly, and the
logarithmic score sums them:

``` julia
epil.cpo = fit.cpo.cpo
epil.pit = fit.cpo.pit
(log_score = -sum(log, fit.cpo.cpo), failures = count(>(0), fit.cpo.failure))
```

    (log_score = 612.8411281773872, failures = 234)

``` julia
first(sort(epil[:, [:Ind, :y, :Base, :cpo, :pit]], :cpo), 5)
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   Ind |     y |  Base |        cpo |        pit |
|----:|------:|------:|------:|-----------:|-----------:|
|     | Int64 | Int64 | Int64 |   Float64? |   Float64? |
|   1 |    25 |    76 |    55 | 8.60854e-5 |   0.165035 |
|   2 |    56 |     1 |    22 | 0.00226331 | 0.00271113 |
|   3 |    56 |    23 |    22 | 0.00252276 |   0.884012 |
|   4 |    39 |    18 |    41 | 0.00334777 |   0.950677 |
|   5 |     8 |    40 |    52 | 0.00424156 |   0.796112 |

</div>

The fit flags 234 of the 236 CPOs as failures, values that it could not
compute reliably from the fit to all the data: where the leave-one-out
density fails, as R-INLA flags it, and where the regularisation of its
division by the likelihood shapes it. These take the CPO and PIT of the
Gaussian approximation without the observation instead (see [model
criteria](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/inla/#Model-criteria)).
R-INLA flags 160 of them and keeps their values, whose logarithmic score
is 1359 (see the R vignette); its forked build, which also flags the
CPOs that the regularisation shapes, flags all 236, with the same values
(see “Comparison with R-INLA”).

## Refitting the CPOs

INLA computes the CPOs from the fit to all the data, by dividing each
observation’s likelihood out of the posterior of its linear predictor
(Held et al. 2010). That works when an observation has little influence
on its own predictor. Here each count has an effect of its own,
$e_{jk}$, which it dominates: leaving the count out returns the effect
to its prior, and the result depends on the tails of the approximation,
where it is least accurate.

`refit_cpo`, R-INLA’s `inla.cpo`, refits the model without each flagged
observation, and computes its CPO and PIT from the refit. With
`force = true` it refits the model without each of the 236 observations
in turn:

``` julia
refit = refit_cpo(fit; force = true)
(log_score = -sum(log, refit.cpo.cpo), failures = count(>(0), refit.cpo.failure))
```

    (log_score = 615.5478278506018, failures = 0)

The refits give the five observations above CPOs between 0.47 and 0.99
times the Gaussian approximation’s:

``` julia
epil.cpo_refit = refit.cpo.cpo
first(sort(epil[:, [:Ind, :y, :Base, :cpo, :cpo_refit]], :cpo), 5)
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   Ind |     y |  Base |        cpo |  cpo_refit |
|----:|------:|------:|------:|-----------:|-----------:|
|     | Int64 | Int64 | Int64 |   Float64? |   Float64? |
|   1 |    25 |    76 |    55 | 8.60854e-5 | 7.01095e-5 |
|   2 |    56 |     1 |    22 | 0.00226331 | 0.00223323 |
|   3 |    56 |    23 |    22 | 0.00252276 | 0.00182252 |
|   4 |    39 |    18 |    41 | 0.00334777 | 0.00158489 |
|   5 |     8 |    40 |    52 | 0.00424156 | 0.00386719 |

</div>

The two CPOs that were not flagged change by the factors in this range:

``` julia
flagged = fit.cpo.failure .> 0
extrema(refit.cpo.cpo[.!flagged] ./ fit.cpo.cpo[.!flagged])
```

    (0.8987344694552559, 0.9217203620411036)

They fall by about 10%. The refits remove the failures, and change the
logarithmic score little, from 613 to 616: the Gaussian approximation’s
CPOs are close to the refits’. From here on, the CPO and PIT values of
this model are the refitted ones.

## Calibration

For a well-calibrated model of a continuous response the PIT values are
uniform. For a count, the predictive distribution function jumps at the
observed value, from $P(Y_i < y_i \mid y_{-i})$, which is
$\text{PIT}_i - \text{CPO}_i$, to $\text{PIT}_i$. The non-randomised PIT
histogram of Czado et al. (2009) spreads each observation uniformly over
its jump; for a well-calibrated model it is flat, at height 1. For the
model with the observation effect the histogram uses the refitted
values:

``` julia
fit_patient = inla(fixed, epil; family = Poisson(), criteria...)
function pit_histogram(f; bins = 10)
    below = f.cpo.pit .- f.cpo.cpo
    mean_pit = [mean(clamp.((u .- below) ./ f.cpo.cpo, 0, 1)) for u in range(0, 1; length = bins + 1)]
    return bins .* diff(mean_pit)
end
panel(f, title) = hline!(bar(0.05:0.1:0.95, pit_histogram(f); bar_width = 0.1, title, legend = false), [1];
                         colour = :black, linestyle = :dash)
plot(panel(fit_patient, "patient effect"), panel(refit, "patient and observation effects");
     link = :y, xlabel = "PIT", ylabel = "relative frequency", titlefontsize = 10, size = (700, 300))
```

<div id="fig-pit">

![](09_model_criteria_files/figure-commonmark/fig-pit-output-1.svg)

Figure 1: Non-randomised PIT histograms of the Poisson models without
and with the observation effect.

</div>

Without the observation effect, the histogram is highest at its ends,
above all at the lower: too many counts fall in the tails of their
predictive distributions, the mark of overdispersion. With the
observation effect, the ends are no longer overfull, and the histogram
is closer to flat.

## Comparing models

The three models of the seizure counts, by their criteria, with the
refitted CPOs of the model with the observation effect:

``` julia
fit_nb = inla(fixed, epil; family = NegativeBinomial(), criteria...)
fits = [fit_patient, refit, fit_nb]
compare(fits) = DataFrame(mlik = [f.mlik.integration for f in fits], DIC = [f.dic.dic for f in fits],
                          WAIC = [f.waic.waic for f in fits], log_score = [-sum(log, f.cpo.cpo) for f in fits])
hcat(DataFrame(model = ["Poisson, patient effect", "Poisson, patient and observation effects",
                        "negative binomial, patient effect"]), compare(fits))
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | mlik | DIC | WAIC | log_score |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | Poisson, patient effect | -696.889 | 1260.83 | 1388.32 | 668.853 |
| 2 | Poisson, patient and observation effects | -658.312 | 1162.5 | 1154.87 | 615.548 |
| 3 | negative binomial, patient effect | -658.68 | 1224.08 | 1225.18 | 615.211 |

</div>

Every criterion ranks the Poisson model with the patient effect alone
last. The other two are close by their marginal likelihoods, which
differ by 0.4 (a Bayes factor of about 1.4), and by their logarithmic
scores, which differ by 0.3, but DIC and WAIC favour the observation
effect by about 60 and 70. These two do not compare like with like. The
observation effects are part of the Poisson model’s latent field, so its
DIC and WAIC measure how well it predicts each count given that count’s
own effect, while the negative binomial likelihood averages over the
overdispersion (Millar 2009). The refitted CPOs integrate each count’s
own effect out, as the negative binomial likelihood does, and so compare
the two fairly.

Gómez-Rubio (2020, sec. 2.4.5) compares two models of the SIDS counts in
the same way: a Poisson model with the expected deaths as offset and the
proportion of non-white births as covariate, without and with an iid
effect of the county, whose CPOs are also refitted:

``` julia
sids_poisson = inla(@inlaformula(deaths ~ nonwhite_prop), sids; family = Poisson(), E = :expected,
                    criteria...)
sids_county = inla(@inlaformula(deaths ~ nonwhite_prop + f(id, IID())), sids; family = Poisson(),
                   E = :expected, criteria...)
sids_refit = refit_cpo(sids_county; force = true)
models = ["Poisson", "Poisson, county effect", "Poisson, county effect, refitted CPOs"]
hcat(DataFrame(model = models), compare([sids_poisson, sids_county, sids_refit]))
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                                 |     mlik |     DIC |    WAIC | log_score |
|----:|:--------------------------------------|---------:|--------:|--------:|----------:|
|     | String                                |  Float64 | Float64 | Float64 |   Float64 |
|   1 | Poisson                               | -226.126 | 441.622 | 442.761 |   221.393 |
|   2 | Poisson, county effect                | -227.492 | 430.932 | 437.181 |   219.535 |
|   3 | Poisson, county effect, refitted CPOs | -227.492 | 430.932 | 437.181 |   224.521 |

</div>

Here the criteria disagree. DIC and WAIC favour the county effect, as
they favoured the observation effect of the seizure counts; with one
count per county, it too is an effect per observation, and its compact
CPOs are unreliable: ten are flagged, and some that are not are up to
three times larger than the refits’. The marginal likelihood favours the
model without it, by a Bayes factor of about 4, and so does the
logarithmic score of the refitted CPOs, while that of the compact ones
favours it. Gómez-Rubio (2020), with an earlier version of R-INLA, finds
smaller differences in DIC and WAIC, and prefers the simpler model.

## Comparison with R-INLA

The [R vignette](R/09_model_criteria.qmd) fits the models with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here the model with both random
effects is also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(full, epil; family = Poisson(), criteria..., numerics = INLACompat())
comparison_table(fit, fit_compat, "epil_full")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 1.5744 (0.07649) | 1.5744 (0.0765) | 1.5744 (0.0765) | 1.5744 (0.0765) |
| ClBase4 | 0.88091 (0.1354) | 0.88091 (0.1354) | 0.88091 (0.1354) | 0.88091 (0.1354) |
| CTrt | -0.3351 (0.1525) | -0.33511 (0.1525) | -0.33511 (0.1525) | -0.33511 (0.1525) |
| CBT | 0.3513 (0.2094) | 0.3513 (0.2094) | 0.3513 (0.2094) | 0.3513 (0.2094) |
| ClAge | 0.48639 (0.3577) | 0.48636 (0.3577) | 0.48636 (0.3577) | 0.48636 (0.3577) |
| CV4 | -0.10396 (0.08585) | -0.10396 (0.08585) | -0.10396 (0.08585) | -0.10396 (0.08585) |
| Precision for Ind | 4.4918 (1.245) | 4.4921 (1.245) | 4.4921 (1.245) | 4.4921 (1.245) |
| Precision for rand | 8.2026 (1.98) | 8.2028 (1.98) | 8.2028 (1.98) | 8.2028 (1.98) |
| log marginal likelihood | -658.31 | -658.75 | -658.75 | -658.75 |

`INLACompat()` reproduces the forked build’s results, and its CPO
failures: it flags all 236 CPOs, and keeps R-INLA’s values, whose
logarithmic score is that of the official build:

``` julia
(failures = count(>(0), fit_compat.cpo.failure), log_score = -sum(log, fit_compat.cpo.cpo))
```

    (failures = 236, log_score = 1358.7499385436097)

The official build differs from the forked one only in the last digits;
the R vignette’s section “Official and forked R-INLA” names the fixes
behind that. The default numerics agree with R-INLA’s means and standard
deviations to within $10^{-3}$ posterior standard deviations, and with
its quantiles to within 0.02, in the upper tails of the precisions.
Their log marginal likelihood is 0.44 higher, as R-INLA’s estimate
includes an offset that depends on its integration design; the two
Gaussian estimates agree (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).
The same offset makes the Bayes factor between the two models of the
SIDS counts about 3 in R-INLA. R-INLA’s official `inla.cpo()` does not
refit in its default mode, a bug that the forked build fixes; the R
vignette refits in R-INLA’s classic mode instead.

## Summary

In this vignette we:

1.  Fitted a Poisson model with patient and observation effects to
    counts of epileptic seizures, with the marginal likelihood, DIC,
    WAIC, CPO and PIT.
2.  Read the effective numbers of parameters of DIC and WAIC, the
    logarithmic score and the CPO failures.
3.  Refitted the model without each observation in turn, with
    `refit_cpo`, as its CPOs from the fit were unreliable.
4.  Checked the calibration of two models with non-randomised PIT
    histograms.
5.  Compared three models of the seizure counts, and two of the SIDS
    counts, by their criteria.
6.  Compared the fit with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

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

<div id="ref-czado2009predictive" class="csl-entry">

Czado, Claudia, Tilmann Gneiting, and Leonhard Held. 2009. “Predictive
Model Assessment for Count Data.” *Biometrics* 65 (4): 1254–61.
<https://doi.org/10.1111/j.1541-0420.2009.01191.x>.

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

<div id="ref-gneiting2007strictly" class="csl-entry">

Gneiting, Tilmann, and Adrian E Raftery. 2007. “Strictly Proper Scoring
Rules, Prediction, and Estimation.” *Journal of the American Statistical
Association* 102 (477): 359–78.
<https://doi.org/10.1198/016214506000001437>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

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

<div id="ref-millar2009comparison" class="csl-entry">

Millar, Russell B. 2009. “Comparison of Hierarchical Bayesian Models for
Overdispersed Count Data Using DIC and Bayes’ Factors.” *Biometrics* 65
(3): 962–69. <https://doi.org/10.1111/j.1541-0420.2008.01162.x>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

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

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

</div>

<div id="ref-symons1983clustering" class="csl-entry">

Symons, M. J., R. C. Grimson, and Y. C. Yuan. 1983. “Clustering of Rare
Events.” *Biometrics* 39 (1): 193–205.
<https://doi.org/10.2307/2530819>.

</div>

<div id="ref-thall1990some" class="csl-entry">

Thall, Peter F., and Stephen C. Vail. 1990. “Some Covariance Models for
Longitudinal Count Data with Overdispersion.” *Biometrics* 46 (3):
657–71. <https://doi.org/10.2307/2532086>.

</div>

<div id="ref-watanabe2010asymptotic" class="csl-entry">

Watanabe, Sumio. 2010. “Asymptotic Equivalence of Bayes Cross Validation
and Widely Applicable Information Criterion in Singular Learning
Theory.” *Journal of Machine Learning Research* 11 (116): 3571–94.
<https://jmlr.org/papers/v11/watanabe10a.html>.

</div>

</div>
