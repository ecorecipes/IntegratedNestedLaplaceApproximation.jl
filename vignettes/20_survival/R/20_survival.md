# Survival models with R-INLA: accelerated failure times, stratified hazards and cure
Simon Frost

- [Accelerated failure time models](#accelerated-failure-time-models)
- [A Cox model with a baseline hazard per
  stratum](#a-cox-model-with-a-baseline-hazard-per-stratum)
- [A mixture cure model](#a-mixture-cure-model)

This is the R companion of the [Julia vignette](../20_survival.qmd),
which fits the same models with IntegratedNestedLaplaceApproximation.jl
and compares the results.

The models are a subset of those of Alvares, van Niekerk, Krainski, Rue
and Rustand (2024), “Bayesian survival analysis with INLA”, *Statistics
in Medicine* 43, 3975–4010, whose
[script](https://github.com/DenisRustand/Bayes-surv-INLA) fits them with
the INLAjoint package. Here they are direct `inla()` calls, with
INLAjoint’s default priors where they differ from R-INLA’s: normal
priors with variance 100 for all the fixed effects, including the
intercept. The [survival vignette](../../04_survival/R/04_survival.qmd)
has a Weibull model with a frailty and a Cox model; this one adds two
accelerated failure time models, a Cox model with a baseline hazard per
stratum and a mixture cure model.

The larynx data come from brinla, the R package of Faraway, Wang and Yue
(2018), *Bayesian Regression Modeling with INLA*, and the bmt data from
the smcure package; their licences do not allow them to be redistributed
here, so `../data.R` downloads them and makes the data frames used here,
which it also writes to the CSV files that the Julia vignette reads (see
the [README](../README.md)).

``` r
source("../../common.R")
library(survival)
source("../data.R", chdir = TRUE)    # the data frames larynx and bmt
prior_fixed <- list(mean = 0, prec = 0.01, mean.intercept = 0, prec.intercept = 0.01)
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
$\alpha = 1/\sigma$. This is R-INLA’s `weibullsurv` likelihood with
`variant = 1`, whose linear predictor is $\log\lambda_i = -\mu_i$: the
AFT coefficients are the negated coefficients of the fit. (INLAjoint
uses the default `variant = 0`, $S(t) = \exp(-\lambda_i t^\alpha)$,
whose coefficients are $-\alpha$ times the AFT ones; with $\alpha$ close
to 1 here, the two differ little.) The shape has R-INLA’s default
penalised-complexity prior, which shrinks towards the exponential
distribution, $\alpha = 1$.

``` r
larynx$stage <- factor(larynx$stage)
formula <- inla.surv(time, delta) ~ stage + age_std + diagyr_std
compute <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
fit_weibull <- inla(formula, family = "weibullsurv", data = larynx, control.family = list(variant = 1),
                    control.fixed = prior_fixed, control.compute = compute, control.inla = list(cmin = 0))
fit_weibull$summary.fixed
```

                      mean        sd  0.025quant    0.5quant 0.975quant        mode
    (Intercept) -2.5669021 0.2752865 -3.11405328 -2.56451106 -2.0332996 -2.56448693
    stage2       0.1286456 0.4630181 -0.77995946  0.12851554  1.0379918  0.12851540
    stage3       0.6569174 0.3563080 -0.03831552  0.65542622  1.3606387  0.65542164
    stage4       1.6794485 0.4245207  0.85374264  1.67676487  2.5204000  1.67674834
    age_std      0.2122891 0.1546788 -0.08991706  0.21178395  0.5173729  0.21178302
    diagyr_std  -0.0764470 0.1568862 -0.38669529 -0.07564123  0.2292173 -0.07563786
                         kld
    (Intercept) 1.923311e-08
    stage2      2.288770e-09
    stage3      6.234422e-09
    stage4      1.114192e-08
    age_std     4.546055e-09
    diagyr_std  7.921957e-09

``` r
fit_weibull$summary.hyperpar
```

                                        mean         sd 0.025quant 0.5quant
    alpha parameter for weibullsurv 1.008094 0.05204203  0.9235836 1.001448
                                    0.975quant     mode
    alpha parameter for weibullsurv   1.086279 1.000109

The posteriors of the AFT parameters, the Gumbel scale
$\sigma = 1/\alpha$ and the coefficients $\beta = -\text{coefficient}$:

``` r
zmarginal <- function(m) unlist(inla.zmarginal(m, silent = TRUE))
negated <- lapply(fit_weibull$marginals.fixed, function(m) inla.tmarginal(function(b) -b, m))
rbind("Gumbel scale" = zmarginal(inla.tmarginal(function(a) 1 / a, fit_weibull$marginals.hyperpar[[1]])),
      t(sapply(negated, zmarginal)))
```

                        mean         sd quant0.025   quant0.25    quant0.5
    Gumbel scale  0.99808304 0.04841959  0.9134414  0.96014904  0.99748459
    (Intercept)   2.56683061 0.27353247  2.0353784  2.38027665  2.56400683
    stage2       -0.12863464 0.46005050 -1.0342991 -0.44012787 -0.12926060
    stage3       -0.65686472 0.35402718 -1.3577347 -0.89583420 -0.65596441
    stage4       -1.67935697 0.42181115 -2.5169041 -1.96365059 -1.67738263
    age_std      -0.21227065 0.15368918 -0.5161191 -0.31609624 -0.21202111
    diagyr_std    0.07642359 0.15588503 -0.2280080 -0.02960979  0.07536776
                  quant0.75  quant0.975
    Gumbel scale  1.0349992  1.08628625
    (Intercept)   2.7499499  3.11089940
    stage2        0.1814898  0.77483070
    stage3       -0.4174610  0.03443449
    stage4       -1.3935829 -0.85831944
    age_std      -0.1084078  0.08822645
    diagyr_std    0.1810857  0.38492195

Stage 4 multiplies the survival time by $e^{\beta_4}$, about a fifth:

``` r
zmarginal(inla.tmarginal(function(b) exp(-b), fit_weibull$marginals.fixed$stage4))
```

          mean         sd quant0.025  quant0.25   quant0.5  quant0.75 quant0.975 
    0.20373626 0.08878899 0.08058640 0.14026870 0.18681845 0.24818273 0.42398883 

With standard normal errors $T_i$ is log-normal instead, R-INLA’s
`lognormalsurv` likelihood, whose linear predictor is $\mu_i$ itself and
whose hyperparameter is the precision $1/\sigma^2$:

``` r
fit_lognormal <- inla(formula, family = "lognormalsurv", data = larynx, control.fixed = prior_fixed,
                      control.compute = compute, control.inla = list(cmin = 0))
fit_lognormal$summary.fixed
```

                      mean        sd 0.025quant   0.5quant  0.975quant       mode
    (Intercept)  2.2950484 0.3068886  1.7242616  2.2833634  2.93297396  2.2835874
    stage2      -0.2440411 0.4934137 -1.2188808 -0.2433350  0.72674888 -0.2433582
    stage3      -0.9577110 0.4000653 -1.7623200 -0.9521523 -0.18504157 -0.9523413
    stage4      -1.9890673 0.5088545 -3.0222839 -1.9784838 -1.01669012 -1.9788177
    age_std     -0.2156508 0.1607169 -0.5391172 -0.2133407  0.09452058 -0.2134251
    diagyr_std   0.1098080 0.1768823 -0.2270886  0.1057381  0.47011004  0.1058672
                         kld
    (Intercept) 2.566077e-07
    stage2      3.923887e-08
    stage3      5.725919e-08
    stage4      8.448928e-08
    age_std     5.797793e-08
    diagyr_std  9.544791e-08

``` r
fit_lognormal$summary.hyperpar
```

                                                      mean        sd 0.025quant
    Precision for the lognormalsurv observations 0.5595905 0.1259519  0.3418479
                                                  0.5quant 0.975quant      mode
    Precision for the lognormalsurv observations 0.5498785   0.833446 0.5302999

The two error distributions fit about equally well:

``` r
criteria <- function(f) c(DIC = f$dic$dic, WAIC = f$waic$waic, LPML = sum(log(f$cpo$cpo)))
rbind(Weibull = criteria(fit_weibull), "log-normal" = criteria(fit_lognormal))
```

                    DIC     WAIC      LPML
    Weibull    295.6455 296.6275 -148.7769
    log-normal 296.7871 297.5247 -148.8541

``` r
km <- survfit(Surv(time, delta) ~ stage, data = larynx)
plot(km, col = 1:4, xlab = "years", ylab = "survival")
t <- seq(0.01, 11, length.out = 200)
alpha <- fit_weibull$summary.hyperpar$mean[1]
sigma <- 1 / sqrt(fit_lognormal$summary.hyperpar$mean[1])
for (s in 1:4) {
    eta <- fit_weibull$summary.fixed$mean[1] + c(0, fit_weibull$summary.fixed$mean[2:4])[s]
    mu <- fit_lognormal$summary.fixed$mean[1] + c(0, fit_lognormal$summary.fixed$mean[2:4])[s]
    lines(t, exp(-(exp(eta) * t)^alpha), col = s)
    lines(t, pnorm((log(t) - mu) / sigma, lower.tail = FALSE), col = s, lty = 2)
}
legend("topright", paste("stage", 1:4), col = 1:4, lty = 1)
```

<div id="fig-aft">

![](20_survival_files/figure-commonmark/fig-aft-1.png)

Figure 1: Kaplan–Meier estimates of survival by stage (steps), and the
survival functions of the Weibull (solid) and log-normal (dashed) models
at the posterior means, for average age and year of diagnosis.

</div>

## A Cox model with a baseline hazard per stratum

A proportional hazards model may let each stage have its own baseline
hazard $h_{0s}$ instead of a proportional effect:

$$h_i(t) = h_{0,\text{stage}_i}(t)\exp(\beta_1\,\text{age}_i + \beta_2\,\text{diagyr}_i).$$

R-INLA fits Cox models as Poisson regressions on data expanded to a row
for each subject and interval of a piecewise constant baseline hazard,
here 15 intervals, whose logarithm is a random walk. `strata.name` names
an integer column of strata, each with its own random walk (replicates
sharing a precision). Each random walk sums to zero, so the levels of
the four baseline hazards are the intercept and the stage effects, and
the random walks give their shapes. (INLAjoint instead leaves the random
walks unconstrained, without an intercept.) As in INLAjoint, the random
walk is a scaled RW1 with a PC prior putting the probability that its
standard deviation exceeds 0.5 at 0.01.

``` r
larynx$stratum <- as.integer(larynx$stage)
fit_cox <- inla(inla.surv(time, delta) ~ stage + age_std + diagyr_std, family = "coxph", data = larynx,
                control.hazard = list(model = "rw1", n.intervals = 15, scale.model = TRUE, strata.name = "stratum",
                                      hyper = list(prec = list(prior = "pc.prec", param = c(0.5, 0.01)))),
                control.fixed = prior_fixed, control.compute = list(dic = TRUE, waic = TRUE),
                control.inla = list(cmin = 0))
fit_cox$summary.fixed
```

                       mean        sd  0.025quant    0.5quant 0.975quant       mode
    (Intercept) -2.53958149 0.2869013 -3.09904987 -2.54087068 -1.9725769 -2.5408139
    stage2       0.11483781 0.4827769 -0.83384110  0.11527273  1.0610003  0.1152633
    stage3       0.60058660 0.3827643 -0.16285916  0.60442241  1.3412725  0.6041308
    stage4       1.66388321 0.4664770  0.74369417  1.66478009  2.5787624  1.6647695
    age_std      0.21223367 0.1543968 -0.09052203  0.21223312  0.5149925  0.2122331
    diagyr_std  -0.07223553 0.1568454 -0.37968246 -0.07227758  0.2354531 -0.0722771
                         kld
    (Intercept) 8.368362e-09
    stage2      1.859305e-09
    stage3      3.052536e-08
    stage4      3.614867e-09
    age_std     5.388599e-11
    diagyr_std  5.251462e-11

``` r
fit_cox$summary.hyperpar
```

                                      mean       sd 0.025quant 0.5quant 0.975quant
    Precision for baseline.hazard 36882.12 548691.5   7.592238 170.4172   94001.76
                                      mode
    Precision for baseline.hazard 12.38633

The data are consistent with flat baseline hazards, so the posterior of
the precision of the random walk has a very long right tail, which
dominates its mean and standard deviation. Its standard deviation
$\tau^{-1/2}$, from the posterior of $\log\tau$, is better behaved:

``` r
zmarginal(inla.tmarginal(function(theta) exp(-theta / 2), fit_cox$internal.marginals.hyperpar[[1]]))
```

           mean          sd  quant0.025   quant0.25    quant0.5   quant0.75 
    0.105528437 0.097472626 0.002907419 0.031899349 0.076433063 0.150088129 
     quant0.975 
    0.361649746 

``` r
h <- fit_cox$summary.random$baseline.hazard
cuts <- unique(h$ID)
beta <- fit_cox$summary.fixed$mean
level <- beta[1] + c(0, beta[2:4])
h0 <- exp(sweep(matrix(h$mean, nrow = length(cuts)), 2, level, "+"))
matplot(cuts, h0, type = "s", lty = 1, col = 1:4, log = "y", ylim = range(h0) * c(1, 2.5), xlab = "years",
        ylab = "baseline hazard")
legend("top", paste("stage", 1:4), col = 1:4, lty = 1, ncol = 4, bty = "n")
```

<div id="fig-cox">

![](20_survival_files/figure-commonmark/fig-cox-1.png)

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

The covariates of the cure probability are given to `inla.surv` as the
matrix `cure`; their coefficients are hyperparameters of the likelihood
(`beta1`, `beta2`). R-INLA’s default priors for them are informative
(precision 100, with mean -4 for `beta1`, i.e. a cure probability near
2%); as in INLAjoint they are normal with variance 100 here.

``` r
cure_prior <- list(prior = "normal", param = c(0, 0.01))
fit_cure <- inla(inla.surv(Time, Status, cure = cbind(1, TRT)) ~ TRT, family = "weibullsurv", data = bmt,
                 control.family = list(hyper = list(beta1 = cure_prior, beta2 = cure_prior)),
                 control.fixed = prior_fixed, control.compute = list(dic = TRUE, waic = TRUE),
                 control.inla = list(cmin = 0))
fit_cure$summary.fixed
```

                      mean        sd 0.025quant   0.5quant 0.975quant       mode
    (Intercept) -6.0187437 0.5881110 -7.2900499 -5.9464268  -5.055448 -6.0056946
    TRT          0.7099909 0.2544265  0.2120174  0.7096732   1.209725  0.7096584
                         kld
    (Intercept) 1.374756e-04
    TRT         5.243839e-10

``` r
fit_cure$summary.hyperpar
```

                                          mean        sd 0.025quant   0.5quant
    alpha parameter for weibullsurv  1.0995224 0.1119913  0.9084894  1.0898314
    beta1 for Weibull-Cure          -0.9923864 0.3402556 -1.6659465 -0.9911163
    beta2 for Weibull-Cure          -0.4003986 0.5044745 -1.3932130 -0.4005143
                                    0.975quant       mode
    alpha parameter for weibullsurv  1.3480658  1.0613988
    beta1 for Weibull-Cure          -0.3262387 -0.9858266
    beta2 for Weibull-Cure           0.5930869 -0.4009920

The cure probability of the allogeneic group,
$\text{logit}^{-1}(\gamma_1)$, and the hazard ratio of autologous to
allogeneic transplants among the uncured, $e^{\beta_2}$:

``` r
rbind("cure probability (allogeneic)" = zmarginal(inla.tmarginal(plogis, fit_cure$marginals.hyperpar[[2]])),
      "hazard ratio (uncured)" = zmarginal(inla.tmarginal(exp, fit_cure$marginals.fixed$TRT)))
```

                                       mean         sd quant0.025 quant0.25
    cure probability (allogeneic) 0.2754419 0.06626472  0.1596664 0.2276632
    hazard ratio (uncured)        2.1000108 0.53900515  1.2381149 1.7122823
                                   quant0.5 quant0.75 quant0.975
    cure probability (allogeneic) 0.2706449 0.3179893  0.4176792
    hazard ratio (uncured)        2.0323670 2.4129871  3.3435607

``` r
km <- survfit(Surv(Time, Status) ~ TRT, data = bmt)
plot(km, lty = 1:2, xlab = "days", ylab = "survival")
t <- seq(0, 1900, length.out = 200)
alpha <- fit_cure$summary.hyperpar$mean[1]
gamma <- fit_cure$summary.hyperpar$mean[2:3]
beta <- fit_cure$summary.fixed$mean
for (trt in 0:1) {
    p <- plogis(gamma[1] + gamma[2] * trt)
    lines(t, p + (1 - p) * exp(-exp(beta[1] + beta[2] * trt) * t^alpha), lty = trt + 1, col = 2)
}
legend("topright", c("allogeneic", "autologous"), lty = 1:2)
```

<div id="fig-cure">

![](20_survival_files/figure-commonmark/fig-cure-1.png)

Figure 3: Kaplan–Meier estimates of survival by transplant type (steps),
and the survival functions of the cure model at the posterior means
(curves), which level off at the cure probabilities.

</div>
