# Model criteria and posterior sampling: epileptic seizures
Simon Frost

- [Model criteria](#model-criteria)
- [Posterior sampling](#posterior-sampling)
- [Comparison with R-INLA](#comparison-with-r-inla)

Thall and Vail’s data record the numbers of epileptic seizures `y` of 59
patients (`Ind`) in four two-week periods (`V4` is 1 for the fourth),
with their treatment (`Trt`: progabide or placebo), baseline seizure
count (`Base`) and age (`Age`). As in R-INLA’s version of the BUGS
example, the covariates are centred: `ClBase4` (the log of a quarter of
the baseline count), `CTrt`, their product `CBT`, `ClAge` (log age) and
`CV4`. The model has a random effect per patient and one per
observation, for overdispersion:

$$y_{jk} \sim \text{Poisson}(\mu_{jk}), \qquad
\log \mu_{jk} = \beta_0 + \beta_1\,\text{ClBase4}_j + \beta_2\,\text{CTrt}_j + \beta_3\,\text{CBT}_j
+ \beta_4\,\text{ClAge}_j + \beta_5\,\text{CV4}_k + b_j + e_{jk}.$$

The [R companion](R/08_criteria_sampling.qmd) fits the same models with
R-INLA.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie, Random, Statistics
include("../parity.jl")
epil = CSV.read("epil.csv", DataFrame)
effect = IID(; precision = PCPrecision(1, 0.01))
formula = @inlaformula(y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, effect) + f(rand, effect))
options = (family = Poisson(), cmin = 0, dic = true, waic = true, cpo = true)
fit = inla(formula, epil; options...)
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

## Model criteria

Is the observation-level effect needed? The deviance information
criterion (DIC), the widely applicable information criterion (WAIC) and
the log score of the leave-one-out predictive densities (CPO) all favour
it:

``` julia
formula_patient = @inlaformula(y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, effect))
fit_patient = inla(formula_patient, epil; options...)
criteria(f) = (DIC = f.dic.dic, WAIC = f.waic.waic, log_score = -sum(log, f.cpo.cpo))
hcat(DataFrame(model = ["patient and observation effects", "patient effect only"]),
     DataFrame([criteria(fit), criteria(fit_patient)]))
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                           |     DIC |    WAIC | log_score |
|----:|:--------------------------------|--------:|--------:|----------:|
|     | String                          | Float64 | Float64 |   Float64 |
|   1 | patient and observation effects |  1162.5 | 1154.87 |   1358.84 |
|   2 | patient effect only             | 1260.83 | 1388.32 |   666.198 |

</div>

The probability integral transform (PIT) values of a calibrated model
are roughly uniform:

``` julia
figure = Figure(size = (500, 350))
hist(figure[1, 1], fit.cpo.pit; bins = 10, axis = (xlabel = "PIT", ylabel = "count"))
figure
```

<div id="fig-pit">

<img
src="08_criteria_sampling_files/figure-commonmark/fig-pit-output-1.png"
width="500" height="350" />

Figure 1: PIT values of the model with both random effects.

</div>

## Posterior sampling

Joint samples from the approximate posterior (R-INLA’s
`inla.posterior.sample`) give any function of the parameters, here the
rate ratio of the treatment, $\exp(\beta_2)$, and the probability that
the treatment reduces the rate of seizures:

``` julia
samples = posterior_sample(Xoshiro(20261125), fit, 4000)
β = vec(samples["CTrt"])
rate_ratio = exp.(β)
sampled = (rate_ratio_mean = mean(rate_ratio), rate_ratio_sd = std(rate_ratio),
           rate_ratio_quantiles = quantile(rate_ratio, [0.025, 0.5, 0.975]), prob_reduction = mean(β .< 0))
```

    (rate_ratio_mean = 0.7220396041201954, rate_ratio_sd = 0.11098694959602218, rate_ratio_quantiles = [0.524564853387028, 0.7141150279317253, 0.9532410173455702], prob_reduction = 0.988)

## Comparison with R-INLA

The same models under `INLACompat()`, which reproduces R-INLA’s
approximations with R-INLA’s GPL-licensed numerics from the companion
package INLACompatGPL (loaded above):

``` julia
compat = INLACompat()
fit_compat = inla(formula, epil; options..., numerics = compat)
fit_patient_compat = inla(formula_patient, epil; options..., numerics = compat)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fit_compat.summary_fixed, r.full.summary_fixed)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    R mean | Julia mean |      R sd |  Julia sd |
|----:|:------------|----------:|-----------:|----------:|----------:|
|     | String      |   Float64 |    Float64 |   Float64 |   Float64 |
|   1 | (Intercept) |   1.57439 |    1.57439 | 0.0764952 | 0.0764952 |
|   2 | ClBase4     |  0.880909 |   0.880909 |  0.135449 |  0.135449 |
|   3 | CTrt        | -0.335107 |  -0.335107 |  0.152503 |  0.152503 |
|   4 | CBT         |  0.351298 |   0.351298 |  0.209423 |  0.209423 |
|   5 | ClAge       |  0.486364 |   0.486364 |  0.357747 |  0.357747 |
|   6 | CV4         | -0.103959 |  -0.103959 | 0.0858531 | 0.0858531 |

</div>

Under `INLACompat()` both fits are R-INLA’s bit for bit: every summary,
both log marginal likelihoods, DIC, WAIC and the CPO and PIT values.
That holds for R-INLA with the fixes of the bugs that this package
fixes, the reference (see the [vignettes’ README](../README.md)). The
official R-INLA differs from it in its last digits, by up to 1.8e-5
posterior standard deviations (the hyperparameters, with both random
effects) and 2.5e-5 in the CPO values (relative): with both random
effects through the fix of its skewness correction of the
hyperparameters’ standard deviations, which starts one of its two
evaluations from the latent field that the other left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
and with the patient effect only through that of its VB correction of
the mean, which takes its steps in the units of the nodes’ variances
([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)).
The modes of transformed marginals (hrue/r-inla#130, item 15) differ
too, and the tables leave them out. Exact numerics differ where R-INLA
approximates: most visibly in the log marginal likelihood, whose
“integration” estimate in R-INLA carries an offset from its integration
design, and in the summaries of weakly identified hyperparameters.

The largest differences from R-INLA, in units of R-INLA’s posterior
standard deviation (absolute differences for the marginal likelihood,
DIC, WAIC and PIT values; CPO values relative to R-INLA’s; 0 is bit for
bit): `INLACompat()` against R-INLA with the fixes and against the
official R-INLA, and exact numerics against R-INLA with the fixes. Both
random effects:

``` julia
parity(r.full, r_official.full; INLACompat = fit_compat, Exact = fit)
```

<div><div style = "float: left;"><span>10×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 1.1e-06                | 1.3e-03 |
|   2 | Hyperparameters (sd)    | 0          | 1.8e-05                | 1.6e-02 |
|   3 | Random effect Ind (sd)  | 0          | 1.9e-06                | 1.6e-03 |
|   4 | Random effect rand (sd) | 0          | 6.9e-07                | 1.3e-03 |
|   5 | Fitted values (sd)      | 0          | 9.6e-07                | 2.1e-03 |
|   6 | Log marginal likelihood | 0          | 1.9e-07                | 4.4e-01 |
|   7 | DIC                     | 0          | 4.2e-06                | 1.4e-02 |
|   8 | WAIC                    | 0          | 3.4e-06                | 2.5e-03 |
|   9 | CPO (relative)          | 0          | 2.5e-05                | 3.2e-02 |
|  10 | PIT                     | 0          | 5.3e-06                | 7.0e-04 |

</div>

and the patient effect only:

``` julia
parity(r.patient, r_official.patient; INLACompat = fit_patient_compat, Exact = fit_patient)
```

<div><div style = "float: left;"><span>9×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 3.0e-07                | 1.1e-03 |
|   2 | Hyperparameters (sd)    | 0          | 1.3e-08                | 5.1e-04 |
|   3 | Random effect Ind (sd)  | 0          | 1.3e-07                | 1.1e-03 |
|   4 | Fitted values (sd)      | 0          | 2.4e-07                | 1.8e-03 |
|   5 | Log marginal likelihood | 0          | 3.0e-08                | 3.9e-01 |
|   6 | DIC                     | 0          | 1.4e-06                | 4.3e-03 |
|   7 | WAIC                    | 0          | 3.2e-06                | 2.0e-03 |
|   8 | CPO (relative)          | 0          | 4.5e-07                | 3.8e-04 |
|   9 | PIT                     | 0          | 3.7e-08                | 4.5e-05 |

</div>

Posterior samples are Monte Carlo estimates, which differ between any
two samplers, and between any two of R-INLA’s runs:
`inla.posterior.sample`’s draws change from run to run, with either
build, although the companion gives it a seed (between two renders of
the companion, its estimates of the rate ratio moved by up to 4e-3). So
the samplers are compared within a Monte Carlo tolerance: their
estimates should differ by less than three standard errors of the
difference ($|z| < 3$), against the R companion’s draws with the fixed
builds (`z`, and the column `within_3_se`) and with the official ones
(`z_official`):

``` julia
function z_scores(s)
    se_mean = sqrt(sampled.rate_ratio_sd^2 / length(β) + s.rate_ratio_sd^2 / s.n)
    p = (sampled.prob_reduction + s.prob_reduction) / 2
    se_prob = sqrt(p * (1 - p) * (1 / length(β) + 1 / s.n))
    return [(sampled.rate_ratio_mean - s.rate_ratio_mean) / se_mean, (sampled.prob_reduction - s.prob_reduction) / se_prob]
end
s, s_official = r.sampled, r_official.sampled
DataFrame(quantity = ["mean rate ratio", "P(treatment reduces seizures)"],
          R = [s.rate_ratio_mean, s.prob_reduction], Julia = [sampled.rate_ratio_mean, sampled.prob_reduction],
          z = z_scores(s), z_official = z_scores(s_official), within_3_se = abs.(z_scores(s)) .< 3)
```

<div><div style = "float: left;"><span>2×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantity | R | Julia | z | z_official | within_3_se |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Bool |
| 1 | mean rate ratio | 0.721333 | 0.72204 | 0.285608 | 0.348956 | true |
| 2 | P(treatment reduces seizures) | 0.98725 | 0.988 | 0.303394 | 0.0 | true |

</div>
