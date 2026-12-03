# Model criteria and posterior sampling with R-INLA: epileptic seizures
Simon Frost

- [Model criteria](#model-criteria)
- [Posterior sampling](#posterior-sampling)

This is the R companion of the [Julia
vignette](../08_criteria_sampling.qmd), which fits the same models with
IntegratedNestedLaplaceApproximation.jl and compares the results.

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

``` r
source("../../common.R")
epil <- read.csv("../epil.csv")
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
compute <- list(dic = TRUE, waic = TRUE, cpo = TRUE, config = TRUE)
fit <- inla(y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, model = "iid", hyper = pc) +
                f(rand, model = "iid", hyper = pc),
            family = "poisson", data = epil, control.predictor = list(compute = TRUE, link = 1),
            control.compute = compute, control.inla = list(cmin = 0))
fit$summary.fixed
```

                      mean         sd 0.025quant   0.5quant  0.975quant       mode
    (Intercept)  1.5743862 0.07649516  1.4220431  1.5750492  1.72295770  1.5750422
    ClBase4      0.8809090 0.13544857  0.6141170  0.8809933  1.14724177  0.8809970
    CTrt        -0.3351071 0.15250323 -0.6367044 -0.3345550 -0.03664757 -0.3345628
    CBT          0.3512981 0.20942273 -0.0605092  0.3512240  0.76356117  0.3512341
    ClAge        0.4863643 0.35774708 -0.2205779  0.4874606  1.18713499  0.4874599
    CV4         -0.1039586 0.08585308 -0.2718130 -0.1042029  0.06527796 -0.1042047
                         kld
    (Intercept) 3.130937e-08
    ClBase4     2.281446e-08
    CTrt        2.200174e-08
    CBT         2.028926e-08
    ClAge       2.186733e-08
    CV4         4.456477e-09

## Model criteria

Is the observation-level effect needed? The deviance information
criterion (DIC), the widely applicable information criterion (WAIC) and
the log score of the leave-one-out predictive densities (CPO) all favour
it:

``` r
fit_patient <- inla(y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, model = "iid", hyper = pc),
                    family = "poisson", data = epil, control.predictor = list(compute = TRUE, link = 1),
                    control.compute = compute, control.inla = list(cmin = 0))
criteria <- function(f) c(DIC = f$dic$dic, WAIC = f$waic$waic, "log score" = -sum(log(f$cpo$cpo)))
rbind("patient and observation effects" = criteria(fit), "patient effect only" = criteria(fit_patient))
```

                                         DIC     WAIC log score
    patient and observation effects 1162.511 1154.871 1358.7452
    patient effect only             1260.833 1388.325  666.1971

The probability integral transform (PIT) values of a calibrated model
are roughly uniform:

``` r
hist(fit$cpo$pit, breaks = 10, main = NULL, xlab = "PIT")
```

<div id="fig-pit">

![](08_criteria_sampling_files/figure-commonmark/fig-pit-1.png)

Figure 1: PIT values of the model with both random effects.

</div>

## Posterior sampling

Joint samples from the approximate posterior give any function of the
parameters, here the rate ratio of the treatment, $\exp(\beta_2)$, and
the probability that the treatment reduces the rate of seizures:

``` r
samples <- inla.posterior.sample(4000, fit, seed = 20261125)
beta_trt <- inla.posterior.sample.eval(function(...) CTrt, samples)
rate_ratio <- exp(beta_trt)
sampled <- list(rate_ratio_mean = mean(rate_ratio), rate_ratio_sd = sd(rate_ratio),
                rate_ratio_quantiles = unname(quantile(rate_ratio, c(0.025, 0.5, 0.975))),
                prob_reduction = mean(beta_trt < 0), n = length(beta_trt))
str(sampled)
```

    List of 5
     $ rate_ratio_mean     : num 0.721
     $ rate_ratio_sd       : num 0.11
     $ rate_ratio_quantiles: num [1:3] 0.531 0.714 0.958
     $ prob_reduction      : num 0.988
     $ n                   : int 4000
