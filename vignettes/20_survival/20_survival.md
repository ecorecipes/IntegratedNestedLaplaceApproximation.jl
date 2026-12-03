# Survival models: accelerated failure times, stratified hazards and cure
Simon Frost

- [Accelerated failure time models](#accelerated-failure-time-models)
- [A Cox model with a baseline hazard per
  stratum](#a-cox-model-with-a-baseline-hazard-per-stratum)
- [A mixture cure model](#a-mixture-cure-model)
- [Comparison with R-INLA](#comparison-with-r-inla)

The models are a subset of those of Alvares, van Niekerk, Krainski, Rue
and Rustand (2024), “Bayesian survival analysis with INLA”, *Statistics
in Medicine* 43, 3975–4010, whose
[script](https://github.com/DenisRustand/Bayes-surv-INLA) fits them with
the INLAjoint package, with INLAjoint’s default priors where they differ
from R-INLA’s: normal priors with variance 100 for all the fixed
effects, including the intercept. The [survival
vignette](../04_survival/04_survival.qmd) has a Weibull model with a
frailty and a Cox model; this one adds two accelerated failure time
models, a Cox model with a baseline hazard per stratum and a mixture
cure model.

The [R companion](R/20_survival.qmd) fits the same models with R-INLA.
The larynx data come from brinla, the R package of Faraway, Wang and Yue
(2018), *Bayesian Regression Modeling with INLA*, and the bmt data from
the smcure package; their licences do not allow them to be redistributed
here, so the companion’s `data.R` downloads them and writes the CSV
files read below (see the [README](README.md)): render the companion
first.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie, Random
using IntegratedNestedLaplaceApproximation: laplace
include("../parity.jl")
larynx = CSV.read("larynx.csv", DataFrame)
bmt = CSV.read("bmt.csv", DataFrame)
priors = (mean = 0, prec = 0.01, mean_intercept = 0, prec_intercept = 0.01)
colours = (:steelblue, :darkorange, :seagreen, :crimson)
# The Kaplan-Meier estimate: the event times and the survival probability after each.
function kaplan_meier(time, event)
    t = sort(unique(time[event .== 1]))
    s = cumprod([1 - count((time .== u) .& (event .== 1)) / count(time .>= u) for u in t])
    return [0; t], [1; s]
end
nothing
```

## Accelerated failure time models

The larynx data are the survival times `time` (years) of 90 men with
cancer of the larynx, censored when `delta` is 0, with the stage of the
disease (1 to 4), the age `age` and year `diagyr` of diagnosis, and
these two standardised (`age_std`, `diagyr_std`). An accelerated failure
time (AFT) model makes the logarithm of the survival time linear in the
covariates:

$$\log T_i = \mu_i + \sigma\epsilon_i, \qquad
\mu_i = \beta_1 + \beta_2 I(\text{stage}_i = 2) + \beta_3 I(\text{stage}_i = 3)
+ \beta_4 I(\text{stage}_i = 4) + \beta_5\,\text{age}_i + \beta_6\,\text{diagyr}_i,$$

with errors $\epsilon_i$ of a standard distribution. If they follow the
(minimum) Gumbel distribution, $T_i$ is Weibull, with survival function
$S(t) = \exp(-(\lambda_i t)^\alpha)$, $\lambda_i = e^{-\mu_i}$ and shape
$\alpha = 1/\sigma$: the Weibull likelihood with `variant = 1` (R-INLA’s
`weibullsurv` with `variant = 1`), whose linear predictor is
$\log\lambda_i = -\mu_i$, so that the AFT coefficients are the negated
coefficients of the fit. The shape has R-INLA’s default penalised
complexity prior, which shrinks towards the exponential distribution,
$\alpha = 1$.

The response `SurvivalTime(time, delta)` is R-INLA’s
`inla.surv(time, delta)`. The stages are numbers, so they are made
strings to be a factor, as R’s `factor(stage)`; `survival = true` gives
the `Likelihood` R-INLA’s `weibullsurv` (rather than `weibull`) names.

``` julia
larynx.stratum = larynx.stage
larynx.stage = string.(larynx.stage)
formula = @inlaformula(SurvivalTime(time, delta) ~ stage + age_std + diagyr_std)
weibull_aft = Likelihood(Weibull; variant = 1, survival = true)
criteria = (dic = true, waic = true, cpo = true)
fit_weibull = inla(formula, larynx; family = weibull_aft, control_fixed = priors, cmin = 0, criteria...)
fit_weibull.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -2.56684 | 0.275263 | -3.11368 | -2.56445 | -2.03354 | -2.55962 | 0.000228718 |
| 2 | stage2 | 0.128656 | 0.46299 | -0.779456 | 0.128526 | 1.03751 | 0.128267 | 2.10555e-5 |
| 3 | stage3 | 0.656881 | 0.356285 | -0.0379703 | 0.655388 | 1.36022 | 0.652406 | 6.97818e-5 |
| 4 | stage4 | 1.67938 | 0.42449 | 0.854135 | 1.67669 | 2.51987 | 1.6713 | 0.000130551 |
| 5 | age_std | 0.212278 | 0.154669 | -0.0897637 | 0.211772 | 0.517196 | 0.210764 | 4.95394e-5 |
| 6 | diagyr_std | -0.0764263 | 0.156876 | -0.386505 | -0.0756194 | 0.229071 | -0.0740058 | 9.17208e-5 |

</div>

``` julia
fit_weibull.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 1.00774 | 0.0523008 | 0.920019 | 1.00455 | 1.1086 | 0.999654 |

</div>

The posteriors of the AFT parameters, the Gumbel scale
$\sigma = 1/\alpha$ and the coefficients $\beta = -\text{coefficient}$:

``` julia
gumbel_scale = transform_marginal(α -> 1 / α, fit_weibull.marginals_hyperpar["alpha parameter for weibullsurv"])
negated = [transform_marginal(b -> -b, fit_weibull.marginals_fixed[name]) for name in fit_weibull.summary_fixed.name]
insertcols!(DataFrame(summarise.([gumbel_scale; negated])), 1,
            :parameter => ["Gumbel scale"; fit_weibull.summary_fixed.name])
```

<div><div style = "float: left;"><span>7×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | parameter | mean | sd | quant0_025 | quant0_25 | quant0_5 | quant0_75 | quant0_975 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Gumbel scale | 0.994981 | 0.0513383 | 0.902038 | 0.955859 | 0.995467 | 1.03391 | 1.08693 |
| 2 | (Intercept) | 2.56684 | 0.275263 | 2.03354 | 2.38048 | 2.56445 | 2.75062 | 3.11368 |
| 3 | stage2 | -0.128656 | 0.46299 | -1.03751 | -0.439798 | -0.128526 | 0.182626 | 0.779456 |
| 4 | stage3 | -0.656881 | 0.356285 | -1.36022 | -0.895566 | -0.655388 | -0.416577 | 0.0379703 |
| 5 | stage4 | -1.67938 | 0.42449 | -2.51987 | -1.96333 | -1.67669 | -1.39253 | -0.854135 |
| 6 | age_std | -0.212278 | 0.154669 | -0.517196 | -0.315982 | -0.211772 | -0.108025 | 0.0897637 |
| 7 | diagyr_std | 0.0764263 | 0.156876 | -0.229071 | -0.0294939 | 0.0756194 | 0.181472 | 0.386505 |

</div>

Stage 4 multiplies the survival time by $e^{\beta_4}$, about a fifth:

``` julia
summarise(transform_marginal(b -> exp(-b), fit_weibull.marginals_fixed["stage4"]))
```

    (mean = 0.20398187766109208, sd = 0.09000624576868452, quant0_025 = 0.0804702560610176, quant0_25 = 0.14039062205696856, quant0_5 = 0.1869910664570089, quant0_75 = 0.24844558165905084, quant0_975 = 0.42565108358784415)

With standard normal errors $T_i$ is log-normal instead (R-INLA’s
`lognormalsurv`), whose linear predictor is $\mu_i$ itself and whose
hyperparameter is the precision $1/\sigma^2$:

``` julia
fit_lognormal = inla(formula, larynx; family = LogNormal(), control_fixed = priors, cmin = 0, criteria...)
fit_lognormal.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 2.2964 | 0.305998 | 1.72784 | 2.28468 | 2.93211 | 2.26254 | 0.00459995 |
| 2 | stage2 | -0.245306 | 0.491762 | -1.21633 | -0.244608 | 0.721728 | -0.243285 | 0.00052827 |
| 3 | stage3 | -0.958868 | 0.399941 | -1.76238 | -0.953425 | -0.186542 | -0.943167 | 0.0010141 |
| 4 | stage4 | -1.99101 | 0.508528 | -3.02263 | -1.98052 | -1.01956 | -1.96073 | 0.00165933 |
| 5 | age_std | -0.215635 | 0.160703 | -0.538849 | -0.213329 | 0.0943453 | -0.208996 | 0.00107753 |
| 6 | diagyr_std | 0.109808 | 0.176881 | -0.226983 | 0.10577 | 0.469751 | 0.0981717 | 0.00193975 |

</div>

``` julia
fit_lognormal.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the lognormalsurv observations | 0.559565 | 0.126092 | 0.341468 | 0.549751 | 0.833655 | 0.53007 |

</div>

The two error distributions fit about equally well:

``` julia
lpml(f) = sum(log, f.cpo.cpo)
DataFrame(model = ["Weibull", "log-normal"], DIC = [fit_weibull.dic.dic, fit_lognormal.dic.dic],
          WAIC = [fit_weibull.waic.waic, fit_lognormal.waic.waic], LPML = [lpml(fit_weibull), lpml(fit_lognormal)])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model      |     DIC |    WAIC |     LPML |
|----:|:-----------|--------:|--------:|---------:|
|     | String     | Float64 | Float64 |  Float64 |
|   1 | Weibull    | 295.645 | 296.627 | -148.813 |
|   2 | log-normal | 296.788 | 297.525 | -148.853 |

</div>

`predict` gives the posterior of the survival function of each stage,
for average age and year of diagnosis, from joint samples of the fitted
effects and hyperparameters (a factor stands for its level’s effect):

``` julia
t = range(0.01, 11; length = 100)
newdata = DataFrame(stage = repeat(string.(1:4); inner = length(t)), age_std = 0.0, diagyr_std = 0.0,
                    t = repeat(t, 4))
survival = @inlaformula(~ exp(-(exp(Intercept + stage + age_std + diagyr_std) * t)^alpha_parameter_for_weibullsurv))
curves = predict(fit_weibull, newdata, survival; n = 1000, rng = Xoshiro(20261125))
figure = Figure(size = (650, 420))
axis = Axis(figure[1, 1]; xlabel = "years", ylabel = "survival")
for (k, s) in enumerate(string.(1:4))
    colour = colours[k]
    rows = curves.stage .== s
    band!(axis, t, curves[rows, "q0.025"], curves[rows, "q0.975"]; color = (colour, 0.2))
    lines!(axis, t, curves.mean[rows]; color = colour, label = "stage $s")
    km = larynx.stage .== s
    stairs!(axis, kaplan_meier(larynx.time[km], larynx.delta[km])...; step = :post, color = colour)
end
axislegend(axis)
figure
```

<div id="fig-aft">

<img src="20_survival_files/figure-commonmark/fig-aft-output-1.png"
width="650" height="420" />

Figure 1: Kaplan–Meier estimates of survival by stage (steps), and the
posterior means of the survival functions of the Weibull model with
their 95% intervals.

</div>

## A Cox model with a baseline hazard per stratum

A proportional hazards model may let each stage have its own baseline
hazard $h_{0s}$ instead of a proportional effect:

$$h_i(t) = h_{0,\text{stage}_i}(t)\exp(\beta_1\,\text{age}_i + \beta_2\,\text{diagyr}_i).$$

As in R-INLA, `CoxPH` fits Cox models as Poisson regressions on data
expanded to a row for each subject and interval of a piecewise constant
baseline hazard, here 15 intervals, whose logarithm is a random walk.
`strata` names a column of strata, each with its own random walk
(replicates sharing a precision). Each random walk sums to zero, so the
levels of the four baseline hazards are the intercept and the stage
effects, and the random walks give their shapes. As in INLAjoint, the
random walk is a scaled RW1 with a PC prior putting the probability that
its standard deviation exceeds 0.5 at 0.01.

``` julia
hazard = RW1(; scale_model = true, precision = PCPrecision(0.5, 0.01))
cox = CoxPH(; hazard = hazard, n_intervals = 15, strata = :stratum)
fit_cox = inla(formula, larynx; family = cox, control_fixed = priors, cmin = 0, dic = true, waic = true)
fit_cox.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -2.53959 | 0.286897 | -3.09878 | -2.54088 | -1.97287 | -2.54327 | 0.00010012 |
| 2 | stage2 | 0.114853 | 0.482774 | -0.833362 | 0.115289 | 1.06055 | 0.116126 | 1.98747e-5 |
| 3 | stage3 | 0.600625 | 0.382754 | -0.162399 | 0.60447 | 1.3409 | 0.611197 | 0.000468875 |
| 4 | stage4 | 1.66389 | 0.466493 | 0.744286 | 1.66479 | 2.57818 | 1.66655 | 0.000616136 |
| 5 | age_std | 0.212235 | 0.154398 | -0.0903783 | 0.212235 | 0.514852 | 0.212234 | 9.66263e-11 |
| 6 | diagyr_std | -0.0722325 | 0.156847 | -0.379536 | -0.0722747 | 0.235313 | -0.072357 | 2.47315e-7 |

</div>

``` julia
fit_cox.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for baseline.hazard | 46885.8 | 1.65606e6 | 7.57078 | 170.714 | 1.14666e5 | 12.1543 |

</div>

The data are consistent with flat baseline hazards, so the posterior of
the precision of the random walk has a very long right tail, which
dominates its mean and standard deviation. Its standard deviation
$\tau^{-1/2}$, from the posterior of $\log\tau$, is better behaved:

``` julia
log_precision = fit_cox.internal_marginals_hyperpar[fit_cox.internal_summary_hyperpar.name[1]]
summarise(transform_marginal(θ -> exp(-θ / 2), log_precision))
```

    (mean = 0.10561411938750076, sd = 0.09852464382052946, quant0_025 = 0.0029531263878669316, quant0_25 = 0.03195867032643408, quant0_5 = 0.07653600701671706, quant0_75 = 0.15031406012951096, quant0_975 = 0.3634373385794306)

``` julia
h = fit_cox.summary_random["baseline.hazard"]
cuts = unique(h.ID)
β = fit_cox.summary_fixed.mean
level = β[1] .+ [0; β[2:4]]
h0 = exp.(reshape(h.mean, length(cuts), 4) .+ level')
figure = Figure(size = (650, 400))
axis = Axis(figure[1, 1]; xlabel = "years", ylabel = "baseline hazard", yscale = log10)
for s in 1:4
    stairs!(axis, cuts, h0[:, s]; step = :post, color = colours[s], label = "stage $s")
end
axislegend(axis; position = :rc)
figure
```

<div id="fig-cox">

<img src="20_survival_files/figure-commonmark/fig-cox-output-1.png"
width="650" height="400" />

Figure 2: Posterior means of the baseline hazards of the four stages, at
average age and year of diagnosis, on a log scale.

</div>

## A mixture cure model

The bmt data are the times `Time` (days) to death of 91 patients with
refractory acute lymphoblastic leukaemia after a bone marrow transplant,
censored when `Status` is 0, and the type of transplant, `TRT` (1
autologous, 0 allogeneic). Some patients appear to be cured, never dying
of the disease. In a mixture cure model patient $i$ is cured with
probability $p_i$, with
$\text{logit}(p_i) = \gamma_1 + \gamma_2\,\text{TRT}_i$, and otherwise
has a Weibull survival time with proportional hazards
($S(t) = \exp(-\lambda_i t^\alpha)$, `variant = 0`):

$$S_i(t) = p_i + (1 - p_i)\exp(-\lambda_i t^\alpha), \qquad \log\lambda_i = \beta_1 + \beta_2\,\text{TRT}_i.$$

The covariates of the cure probability are the `cure` vector of each
`SurvivalTime` (R-INLA’s `inla.surv(..., cure = cbind(1, TRT))`), and
`cure = 2` gives the `Likelihood` their coefficients, hyperparameters
named `beta1` and `beta2`. R-INLA’s default priors for them are
informative (precision 100, with mean -4 for `beta1`, a cure probability
near 2%); as in INLAjoint they are normal with variance 100 here.

``` julia
bmt.y = [SurvivalTime(t, s; cure = [1, trt]) for (t, s, trt) in zip(bmt.Time, Int.(bmt.Status), bmt.TRT)]
cure_prior = GaussianPrior(0, 0.01)
weibull_cure = Likelihood(Weibull; survival = true, cure = 2, beta1 = cure_prior, beta2 = cure_prior)
formula_cure = @inlaformula(y ~ TRT)
fit_cure = inla(formula_cure, bmt; family = weibull_cure, control_fixed = priors, cmin = 0, dic = true, waic = true)
fit_cure.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -6.03399 | 0.589829 | -7.2856 | -5.96433 | -5.06456 | -5.97515 | 0.166259 |
| 2 | TRT | 0.71066 | 0.254388 | 0.212949 | 0.71036 | 1.21003 | 0.709719 | 3.88867e-6 |

</div>

``` julia
fit_cure.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 1.09895 | 0.111204 | 0.90861 | 1.08868 | 1.34301 | 1.06336 |
| 2 | beta1 for Weibull-Cure | -0.991428 | 0.339841 | -1.66301 | -0.989036 | -0.330934 | -0.981241 |
| 3 | beta2 for Weibull-Cure | -0.400071 | 0.504362 | -1.3844 | -0.401878 | 0.592633 | -0.407766 |

</div>

The cure probability of the allogeneic group,
$\text{logit}^{-1}(\gamma_1)$, and the hazard ratio of autologous to
allogeneic transplants among the uncured, $e^{\beta_2}$:

``` julia
cured = transform_marginal(γ -> 1 / (1 + exp(-γ)), fit_cure.marginals_hyperpar["beta1 for Weibull-Cure"])
hazard_ratio = transform_marginal(exp, fit_cure.marginals_fixed["TRT"])
insertcols!(DataFrame(summarise.([cured, hazard_ratio])), 1,
            :quantity => ["cure probability (allogeneic)", "hazard ratio (uncured)"])
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantity | mean | sd | quant0_025 | quant0_25 | quant0_5 | quant0_75 | quant0_975 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | cure probability (allogeneic) | 0.27567 | 0.0665509 | 0.159359 | 0.227987 | 0.271103 | 0.318373 | 0.418013 |
| 2 | hazard ratio (uncured) | 2.1023 | 0.54401 | 1.23732 | 1.71407 | 2.03472 | 2.41606 | 3.35358 |

</div>

The posterior of the survival function of each group,
$p + (1 - p)\exp(-\lambda
t^\alpha)$, from `predict`. In the prediction, `TRT` is the effect of
the treatment, $\beta_2\,\text{TRT}$, so the cure model’s covariate is a
second column, `arm`:

``` julia
inverse_logit(z) = 1 / (1 + exp(-z))
population(p, η, α, t) = p + (1 - p) * exp(-exp(η) * t^α)
days = range(0, 1900; length = 100)
newdata = DataFrame(TRT = repeat([0, 1]; inner = length(days)), arm = repeat([0, 1]; inner = length(days)),
                    t = repeat(days, 2))
curve = @inlaformula(~ population(inverse_logit(beta1_for_Weibull_Cure + beta2_for_Weibull_Cure * arm),
                                  Intercept + TRT, alpha_parameter_for_weibullsurv, t))
curves = predict(fit_cure, newdata, curve; n = 1000, rng = Xoshiro(20261125))
figure = Figure(size = (650, 420))
axis = Axis(figure[1, 1]; xlabel = "days", ylabel = "survival")
for (trt, label) in ((0, "allogeneic"), (1, "autologous"))
    colour = colours[trt + 1]
    rows = curves.TRT .== trt
    band!(axis, days, curves[rows, "q0.025"], curves[rows, "q0.975"]; color = (colour, 0.2))
    lines!(axis, days, curves.mean[rows]; color = colour, label = label)
    group = bmt.TRT .== trt
    stairs!(axis, kaplan_meier(bmt.Time[group], bmt.Status[group])...; step = :post, color = colour)
end
axislegend(axis)
figure
```

<div id="fig-cure">

<img src="20_survival_files/figure-commonmark/fig-cure-output-1.png"
width="650" height="420" />

Figure 3: Kaplan–Meier estimates of survival by transplant type (steps),
and the posterior means of the survival functions of the cure model with
their 95% intervals, which level off at the cure probabilities.

</div>

## Comparison with R-INLA

`numerics = INLACompat()` reproduces R-INLA’s own approximations, with
R-INLA’s GPL-licensed numerics from the companion package INLACompatGPL
(loaded above); the fits above used exact numerics, the default.

``` julia
compat = (cmin = 0, numerics = INLACompat(), control_fixed = priors)
fit_weibull_compat = inla(formula, larynx; family = weibull_aft, compat..., criteria...)
fit_lognormal_compat = inla(formula, larynx; family = LogNormal(), compat..., criteria...)
fit_cox_compat = inla(formula, larynx; family = cox, compat..., dic = true, waic = true)
fit_cure_compat = inla(formula_cure, bmt; family = weibull_cure, compat..., dic = true, waic = true)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fit_weibull_compat.summary_fixed, r.weibull.summary_fixed)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |     R mean | Julia mean |     R sd | Julia sd |
|----:|:------------|-----------:|-----------:|---------:|---------:|
|     | String      |    Float64 |    Float64 |  Float64 |  Float64 |
|   1 | (Intercept) |    -2.5669 |    -2.5669 | 0.275287 | 0.275287 |
|   2 | stage2      |   0.128646 |   0.128646 | 0.463018 | 0.463018 |
|   3 | stage3      |   0.656918 |   0.656918 | 0.356308 | 0.356308 |
|   4 | stage4      |    1.67945 |    1.67945 | 0.424521 | 0.424521 |
|   5 | age_std     |   0.212289 |   0.212289 | 0.154679 | 0.154679 |
|   6 | diagyr_std  | -0.0764471 | -0.0764471 | 0.156886 | 0.156886 |

</div>

Exact numerics differ where R-INLA approximates (the mode, at which
R-INLA’s optimiser stops within its tolerance, the log posterior, the
tabulation of the marginals and the “integration” estimate of the log
marginal likelihood, which carries an offset from R-INLA’s design). The
largest differences from R-INLA, in units of R-INLA’s posterior standard
deviation (absolute differences for the marginal likelihood, DIC, WAIC
and PIT, relative ones for CPO; 0 is bit for bit): `INLACompat()`
against R-INLA with the fixes of the bugs that this package fixes (the
reference; see the [vignettes’ README](../README.md)) and against the
official R-INLA, and exact numerics against R-INLA with the fixes. The
Weibull model:

``` julia
parity(r.weibull, r_official.weibull; INLACompat = fit_weibull_compat, Exact = fit_weibull)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 4.6e-06                | 1.3e-03 |
|   2 | Hyperparameters (sd)    | 0          | 6.5e-05                | 4.3e-01 |
|   3 | Fitted values (sd)      | 0          | 3.6e-06                | 2.3e-03 |
|   4 | Log marginal likelihood | 0          | 3.4e+00                | 1.2e-01 |
|   5 | DIC                     | 0          | 1.5e-05                | 5.2e-04 |
|   6 | WAIC                    | 0          | 1.9e-05                | 7.9e-04 |
|   7 | CPO (relative)          | 0          | 6.6e-07                | 3.6e-02 |
|   8 | PIT                     | 0          | NaN                    | NaN     |

</div>

Under `INLACompat()` the fit is that of R-INLA with the fixes bit for
bit, CPO and PIT values included. R-INLA’s survival likelihoods have no
distribution function: R-INLA with the fixes reports their PIT values as
NA, and so does `INLACompat()`, while the official R-INLA reports 0
([R-INLA bug
019](https://github.com/ecorecipes/r-inla/tree/fix/019-pit-zero-without-cdf))
and exact numerics compute them (for a censored observation, the
midpoint of the range of its PIT), so the PIT row shows NaN for those
two. The official R-INLA’s log marginal likelihoods are also about 3.39
higher: its PC prior for the Weibull shape (`pc.alphaw`, with rate
$\lambda = 5$) adds $\lambda$ to its log density where the density has
$\log\lambda$ (inla-priors.c:1737; [R-INLA bug
029](https://github.com/ecorecipes/r-inla/tree/fix/029-pc-alphaw-lambda-not-log-lambda)),
so its marginal likelihood is $\lambda - \log\lambda \approx
3.39$ too high (as in the kidney example of the survival vignette);
R-INLA with the fixes and this package use the correct density. The
constant does not change the posterior, but the official R-INLA’s
optimiser compares values that differ by it, rounded differently, and
stops at another point within its tolerance, so its summaries differ
from ours by up to 7e-5 posterior standard deviations. Removing the
offset from its value leaves

``` julia
fit_weibull_compat.mlik.integration - (r_official.weibull.mlik.integration - (5 - log(5)))
```

    5.5609992330118985e-5

Under exact numerics the 0.975 quantile of the shape differs by about
0.4 standard deviations, and here neither result is accurate. The mode
of the shape is $\alpha = 1$, the exponential model, where its PC prior,
a function of the distance from that model, has a cusp. A
finite-difference Hessian across the cusp overestimates the curvature of
$\log\tilde\pi(\theta \mid y)$, so the eleven points of the integration
design (R-INLA’s and this package’s) span only $0.92 < \alpha < 1.09$,
over which the log posterior falls by less than 1:

``` julia
[(alpha = exp(0.1 * c.θ[1]), log_posterior = c.log_posterior - fit_weibull.theta.mode.log_posterior)
 for c in fit_weibull.theta.configurations]
```

    11-element Vector{@NamedTuple{alpha::Float64, log_posterior::Float64}}:
     (alpha = 0.918215927459421, log_posterior = -0.8053563318876797)
     (alpha = 0.9408751874730218, log_posterior = -0.5328976319640901)
     (alpha = 0.958235841251735, log_posterior = -0.35048342820377343)
     (alpha = 0.9759168268912912, log_posterior = -0.18723926809994396)
     (alpha = 0.987885027162215, log_posterior = -0.08923037091938113)
     (alpha = 0.9999999999999991, log_posterior = -2.176335556214326e-9)
     (alpha = 1.0127115672187796, log_posterior = -0.08671194763758194)
     (alpha = 1.025584718378718, log_posterior = -0.18155873701235237)
     (alpha = 1.0452019152310008, log_posterior = -0.3394183087448255)
     (alpha = 1.065194346235514, log_posterior = -0.5164511768526836)
     (alpha = 1.092447043602553, log_posterior = -0.7832371371027023)

R-INLA’s summaries of $\alpha$, which `INLACompat()` reproduces, come
from its density tabulated over about that range; exact numerics
integrate the fitted density over the whole line. On a fine grid of
$\theta$ (with $\alpha = e^{0.1\theta}$), the posterior of the shape is
about twice as wide as either says (R-INLA’s own log posterior,
evaluated on such a grid with $\theta$ fixed, gives the same):

``` julia
θ_grid = range(-8, 8; length = 801)
log_post = [laplace(fit_weibull.compiled.model, [t]; cmin = 0).log_posterior for t in θ_grid]
w = exp.(log_post .- maximum(log_post))
w ./= sum(w)
α = exp.(0.1 .* θ_grid)
α_mean = sum(w .* α)
(mean = α_mean, sd = sqrt(sum(w .* (α .- α_mean) .^ 2)), q025 = α[findfirst(>=(0.025), cumsum(w))],
 q975 = α[findfirst(>=(0.975), cumsum(w))])
```

    (mean = 1.006755054811636, sd = 0.09615676296141261, q025 = 0.8236579042685769, q975 = 1.2165269053343162)

The log-normal model:

``` julia
parity(r.lognormal, r_official.lognormal; INLACompat = fit_lognormal_compat, Exact = fit_lognormal)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 2.4e-08                | 1.2e-02 |
|   2 | Hyperparameters (sd)    | 0          | 2.7e-08                | 3.0e-03 |
|   3 | Fitted values (sd)      | 0          | 4.9e-08                | 1.2e-02 |
|   4 | Log marginal likelihood | 0          | 3.2e-09                | 3.9e-01 |
|   5 | DIC                     | 0          | 2.2e-08                | 1.3e-03 |
|   6 | WAIC                    | 0          | 9.2e-08                | 6.3e-04 |
|   7 | CPO (relative)          | 0          | 2.6e-08                | 2.9e-03 |
|   8 | PIT                     | 0          | NaN                    | NaN     |

</div>

For censored observations R-INLA evaluates the log-normal CDF with an
approximation of $\Phi$ (`inla_cdf_normal_fast`,
inla-likelihood.c:1626), which `INLACompat()` reproduces: the fit is
that of R-INLA with the fixes bit for bit, and the official R-INLA’s to
5e-8 posterior standard deviations, through the fix of its skewness
correction of the hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start);
the PIT row again shows the official R-INLA’s zeros). Exact numerics use
the exact CDF, and their fixed effects and fitted values differ by about
$10^{-2}$ standard deviations, ten times as much as for the Weibull
model.

The stratified Cox model (R’s fitted values, one per row of the expanded
data, are not in its results):

``` julia
parity(r.cox, r_official.cox; INLACompat = fit_cox_compat, Exact = fit_cox)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 0 | 5.8e-08 | 1.3e-03 |
| 2 | Hyperparameters (sd) | 0 | 3.0e-07 | 2.0e+00 |
| 3 | Random effect baseline.hazard (sd) | 0 | 2.5e-07 | 1.9e-01 |
| 4 | Log marginal likelihood | 0 | 1.8e-08 | 2.9e-01 |
| 5 | DIC | 0 | 1.4e-08 | 2.4e-03 |
| 6 | WAIC | 0 | 6.7e-08 | 1.6e-05 |

</div>

Under `INLACompat()` it is that of R-INLA with the fixes bit for bit,
including the posterior standard deviation of the precision of the
baseline hazards, whose long right tail (see above) depends on the far
end of R-INLA’s tabulated density. The official R-INLA’s differs in its
last digits, by up to 3e-7 posterior standard deviations, through the
fixes of its skewness correction ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
and of its VB correction of the mean ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)
and [R-INLA bug
124](https://github.com/ecorecipes/r-inla/tree/fix/124-vb-mean-correction-constrained-combinations):
each random walk sums to zero, and the correction takes all its nodes).
Exact numerics integrate that tail further: their standard deviation of
the precision is three times R-INLA’s, and the baseline hazards’
quantiles, which mix over it, differ by up to about 0.2 standard
deviations.

The cure model:

``` julia
parity(r.cure, r_official.cure; INLACompat = fit_cure_compat, Exact = fit_cure)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 7.3e-03                | 2.3e-02 |
|   2 | Hyperparameters (sd)    | 0          | 1.2e-02                | 3.3e-02 |
|   3 | Fitted values (sd)      | 0          | 7.8e-03                | 3.4e-02 |
|   4 | Log marginal likelihood | 0          | 3.4e+00                | 1.3e+00 |
|   5 | DIC                     | 0          | 1.7e-02                | 3.0e-02 |
|   6 | WAIC                    | 0          | 8.4e-03                | 8.8e-03 |

</div>

Under `INLACompat()` the fit is that of R-INLA with the fixes bit for
bit. The official R-INLA’s differs more, through two bugs: the
`pc.alphaw` offset of the log marginal likelihood ([R-INLA bug
029](https://github.com/ecorecipes/r-inla/tree/fix/029-pc-alphaw-lambda-not-log-lambda)),
and its line search’s robust quadratic minimum, which refines the
minimum of its grid by Newton steps whatever the curvature, so that
where the fit is concave it steps to its maximum ([R-INLA bug
120](https://github.com/ecorecipes/r-inla/tree/fix/120-robust-line-minimum-concave)).
On that path the official R-INLA’s optimiser stops elsewhere, and its
summaries differ from ours by up to 1.2e-2 posterior standard deviations
(hyperparameters) and its DIC by 1.7e-2. Without the offset its marginal
likelihood differs by

``` julia
fit_cure_compat.mlik.integration - (r_official.cure.mlik.integration - (5 - log(5)))
```

    0.0012064695474123255

Exact numerics find the mode with the analytic gradient, about
$2\times 10^{-2}$ posterior standard deviations from where R-INLA’s
optimiser stops, and their summaries differ by about as much.
