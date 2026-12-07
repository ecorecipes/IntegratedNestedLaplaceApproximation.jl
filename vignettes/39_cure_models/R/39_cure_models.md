# Mixture cure models and defective distributions with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Incidence and latency](#incidence-and-latency)
  - [The cure fraction](#the-cure-fraction)
  - [Survival curves](#survival-curves)
- [Comparison with smcure](#comparison-with-smcure)
- [Ignoring the cure](#ignoring-the-cure)
- [The defective Gompertz model](#the-defective-gompertz-model)
- [Allogeneic and autologous
  transplants](#allogeneic-and-autologous-transplants)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Survival models usually assume that every subject would have the event
if followed long enough. When some are **cured**, the survival function
levels off at a plateau instead of falling to 0. A **mixture cure
model** (Farewell 1982) describes the population as a mixture of the
cured, with probability $p_i$, who never have the event, and the
uncured, whose time to the event has a survival function $S_u(t)$:

$$S_i(t) = p_i + (1 - p_i)\, S_u(t \mid \eta_i),
\qquad \operatorname{logit} p_i = \mathbf{z}_i^\top \boldsymbol\beta .$$

The **incidence** part, a logistic regression, gives the probability of
cure; the **latency** part, here a Weibull proportional hazards model
with $S_u(t \mid \eta) = \exp(-e^{\eta} t^\alpha)$ and linear predictor
$\eta_i = \mathbf{x}_i^\top \boldsymbol\gamma$, describes the timing of
the event among the uncured. A covariate can act on both, differently. A
**defective distribution** puts the cure into the survival function
itself: the defective Gompertz distribution (Gieser et al. 1998), with
hazard $\lambda e^{\alpha t}$ and

$$S(t) = \exp\left\{-\frac{\lambda}{\alpha}\left(e^{\alpha t} - 1\right)\right\},
\qquad \lambda = e^{\eta},$$

has a hazard that falls to 0 when $\alpha < 0$, and then $S(t)$ levels
off at the cure fraction $p = e^{\lambda / \alpha}$.

| Term | Meaning |
|:---|:---|
| $p_i$, $\boldsymbol\beta$ | the probability that subject $i$ is cured, and the incidence coefficients |
| $S_u$, $\eta_i$, $\boldsymbol\gamma$ | the survival function of the uncured, its linear predictor and the latency coefficients |
| $\alpha$ | the Weibull shape, or the defective Gompertz’s rate of change of the hazard |
| $\lambda$ | the Gompertz hazard at time 0 |

The vignette follows the cure models of Rustand et al. (2026, sec. 2.7)
and Alvares et al. (2024), and the cure rate model that Gómez-Rubio
(2020, sec. 13.5) fits to the ECOG E1684 trial of interferon alfa-2b
against melanoma (Kirkwood et al. 1996). The data, and a classical
semiparametric fit by the EM algorithm, come from the R package smcure
(Cai et al. 2012); a second data set compares allogeneic and autologous
bone marrow transplants in leukaemia (Kersey et al. 1987). The models
are fitted with integrated nested Laplace approximations (INLA, Rue et
al. 2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and
R (R Core Team 2026), with figures drawn by ggplot2 (Wickham 2016). The
[Julia vignette](../39_cure_models.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(survival)
library(smcure)
library(ggplot2)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. A tuning
step at start-up is timed even so; rarely, it changes the last digits of
a fit with many likelihood terms. TAUCS also avoids R-INLA’s default
solver, sTiles, whose evaluation licence has expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The data are distributed with smcure under the GNU General Public
License, so they are not part of this repository: this vignette writes
them from smcure (version 2.2) to the CSV files that the Julia vignette
reads (render this vignette first), with 17 significant digits.

``` r
write_exact <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
data(e1684, package = "smcure")
data(bmt, package = "smcure")
write_exact(e1684, "../e1684.csv")
write_exact(bmt, "../bmt.csv")
e1684 <- na.omit(e1684)
head(e1684)
```

      TRT FAILTIME FAILCENS         AGE SEX
    1   1  1.15068        1 -11.0359437   0
    2   1  0.62466        1  -5.1290437   0
    3   0  1.89863        0  23.1859563   1
    4   0  0.45479        1  11.1448563   1
    5   0  2.09041        1 -13.3208437   0
    6   1  9.38356        0   0.9421563   0

The Eastern Cooperative Oncology Group’s trial E1684 randomised patients
whose high-risk melanoma had been removed to high-dose interferon
alfa-2b (`TRT` = 1) or to observation (`TRT` = 0) (Kirkwood et al.
1996). `FAILTIME` is the relapse-free time, in years, `FAILCENS` 1 for a
relapse and 0 for a censored time, `AGE` the age in years minus its
mean, and `SEX` 1 for women. One of the 285 patients, whose age and sex
are missing, is left out.

``` r
c(patients = nrow(e1684), relapses = sum(e1684$FAILCENS), longest = max(e1684$FAILTIME))
```

     patients  relapses   longest 
    284.00000 196.00000   9.64384 

The Kaplan–Meier estimates of the two arms level off after about four
years, with a quarter of the observed patients and a third of the
treated ones still free of relapse:

``` r
km_curves <- function(km, labels) {
    group <- rep(labels, km$strata)
    rbind(data.frame(time = 0, survival = 1, group = labels),
          data.frame(time = km$time, survival = km$surv, group = group))
}
km <- km_curves(survfit(Surv(FAILTIME, FAILCENS) ~ TRT, data = e1684), c("observation", "interferon"))
ggplot(km, aes(time, survival, colour = group)) +
    geom_step() +
    labs(x = "years", y = "relapse-free", colour = "arm") +
    theme_minimal()
```

<div id="fig-km">

![](39_cure_models_files/figure-commonmark/fig-km-1.svg)

Figure 1: Kaplan–Meier estimates of relapse-free survival in each arm of
the E1684 trial.

</div>

## The model

The cure probability depends on the arm, and the latency on the arm, age
and sex:

$$\operatorname{logit} p_i = \beta_1 + \beta_2\, \text{TRT}_i, \qquad
\eta_i = \gamma_0 + \gamma_1\, \text{TRT}_i + \gamma_2\, \text{AGE}_i + \gamma_3\, \text{SEX}_i .$$

With age and sex in the incidence too, the 284 patients do not pin down
the posterior of its five hyperparameters, and R-INLA’s fits change with
its build; the incidence is kept to the arm here.

In R-INLA the incidence’s covariates are the `cure` argument of
`inla.surv`, a matrix with a column of ones for $\beta_1$; their
coefficients are hyperparameters of the likelihood, `beta1`, `beta2`, ….
R-INLA’s default priors for them are informative, normal with precision
100 and mean $-4$ for `beta1`, a cure probability near 2%; we give them
the normal prior with variance 100 that INLAjoint gives fixed effects
(Rustand et al. 2026, sec. 2.12). The Weibull shape $\alpha$ has
R-INLA’s default PC prior, and the fixed effects $\boldsymbol\gamma$
R-INLA’s default priors: flat for the intercept, and $N(0, 1000)$ for
the others.

The log-likelihood of a censored time, $\log\{p + (1 - p) S_u(t)\}$, is
not concave in $\eta$: it levels off at $\log p$ as the hazard grows,
and its curvature changes sign. `cmin = 0` bounds below, at 0, the
curvature that R-INLA uses in its Gaussian approximations; without the
bound, the fits differ between R-INLA’s builds (see “Official and forked
R-INLA”).

## Fitting the model

`dic` and `waic` ask for the deviance and widely applicable information
criteria, and `config` keeps what joint posterior samples need:

``` r
vague <- list(prior = "normal", param = c(0, 0.01))
cure_priors <- list(hyper = list(beta1 = vague, beta2 = vague))
compute <- list(dic = TRUE, waic = TRUE, config = TRUE)
fit_cure <- inla(inla.surv(FAILTIME, FAILCENS, cure = cbind(1, TRT)) ~ TRT + AGE + SEX, family = "weibullsurv",
                 data = e1684, control.family = cure_priors, control.inla = list(cmin = 0),
                 control.compute = compute)
```

## Results

### Incidence and latency

``` r
fit_cure$summary.hyperpar[, 1:5]
```

                                          mean         sd  0.025quant   0.5quant
    alpha parameter for weibullsurv  0.9342745 0.05279664  0.83194519  0.9337045
    beta1 for Weibull-Cure          -1.1418380 0.20072833 -1.54178096 -1.1402132
    beta2 for Weibull-Cure           0.5454813 0.26877020  0.02289089  0.5432628
                                    0.975quant
    alpha parameter for weibullsurv  1.0396888
    beta1 for Weibull-Cure          -0.7514503
    beta2 for Weibull-Cure           1.0811234

The odds of cure are about 1.7 times as high with interferon,
$e^{0.55}$, with a 95% credible interval from 1.02 to 2.9. Among the
uncured, the treatment, age and sex barely change the hazard of relapse,
and $\alpha$ is close to 1, a hazard that changes little with time.

``` r
fit_cure$summary.fixed[, 1:5]
```

                        mean          sd  0.025quant     0.5quant  0.975quant
    (Intercept) -0.087260523 0.115272492 -0.31297628 -0.087370351 0.139077170
    TRT         -0.103788900 0.147992617 -0.39412259 -0.103743183 0.186284263
    AGE         -0.006598813 0.005280657 -0.01694622 -0.006601524 0.003764043
    SEX          0.129796691 0.150487594 -0.16539055  0.129829438 0.424797337

### The cure fraction

The cure probability of a patient under observation is
$\operatorname{logit}^{-1}(\beta_1)$, whose posterior follows from that
of $\beta_1$:

``` r
cured_observation <- inla.tmarginal(plogis, fit_cure$marginals.hyperpar[["beta1 for Weibull-Cure"]])
unlist(inla.zmarginal(cured_observation, silent = TRUE)[c("mean", "sd", "quant0.025", "quant0.975")])
```

          mean         sd quant0.025 quant0.975 
    0.24385372 0.03652584 0.17675909 0.31974723 

That of a treated patient,
$\operatorname{logit}^{-1}(\beta_1 + \beta_2)$, needs their joint
posterior, from samples of the hyperparameters:

``` r
set.seed(20261204)
theta <- inla.hyperpar.sample(4000, fit_cure)
cure_probability <- data.frame(observation = plogis(theta[, "beta1 for Weibull-Cure"]),
                               interferon = plogis(theta[, "beta1 for Weibull-Cure"] +
                                                   theta[, "beta2 for Weibull-Cure"]))
t(sapply(cure_probability, function(p) c(mean = mean(p), quantile(p, c(0.025, 0.975)))))
```

                     mean      2.5%     97.5%
    observation 0.2439390 0.1779226 0.3222492
    interferon  0.3561386 0.2798191 0.4372363

About a quarter of the patients under observation are cured, and a third
of the treated ones, the heights of the plateaus of the Kaplan–Meier
estimates.

### Survival curves

The survival function of each arm,
$p + (1 - p) \exp(-e^{\eta} t^\alpha)$, here for a man of average age,
is a function of the hyperparameters and the fixed effects together.
Joint posterior samples of both give its posterior:

``` r
set.seed(20261204)
samples <- inla.posterior.sample(1000, fit_cure, seed = 20261204)
years <- seq(0, 9.5, by = 0.1)
population_survival <- function(sample, trt) {
    h <- sample$hyperpar
    x <- sample$latent
    p <- plogis(h[["beta1 for Weibull-Cure"]] + trt * h[["beta2 for Weibull-Cure"]])
    lambda <- exp(x["(Intercept):1", 1] + trt * x["TRT:1", 1])
    p + (1 - p) * exp(-lambda * years^h[["alpha parameter for weibullsurv"]])
}
curve_summary <- function(draws, label) {
    data.frame(time = years, mean = rowMeans(draws), lower = apply(draws, 1, quantile, 0.025),
               upper = apply(draws, 1, quantile, 0.975), group = label)
}
curves <- rbind(curve_summary(sapply(samples, population_survival, trt = 0), "observation"),
                curve_summary(sapply(samples, population_survival, trt = 1), "interferon"))
```

``` r
ggplot(curves, aes(time, mean, colour = group, fill = group)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.2, colour = NA) +
    geom_line() +
    geom_step(aes(time, survival), data = km, linetype = "dashed") +
    labs(x = "years", y = "relapse-free", colour = "arm", fill = "arm") +
    theme_minimal()
```

<div id="fig-curves">

![](39_cure_models_files/figure-commonmark/fig-curves-1.svg)

Figure 2: Relapse-free survival of a man of average age in each arm:
posterior means and 95% credible intervals of the mixture cure model,
which level off at the cure probabilities, and the Kaplan–Meier
estimates of all patients (steps).

</div>

## Comparison with smcure

smcure fits the same mixture cure model by the EM algorithm, with a Cox
model, whose baseline is left free, for the latency, and a logistic
model of the probability of being *uncured* for the incidence, so that
its incidence coefficients are those of $-\boldsymbol\beta$
(`Var = FALSE` skips its bootstrap standard errors):

``` r
invisible(capture.output(
    fit_smcure <- smcure(Surv(FAILTIME, FAILCENS) ~ TRT + AGE + SEX, cureform = ~TRT, data = e1684, model = "ph",
                         Var = FALSE)
))
data.frame(INLA = c(fit_cure$summary.hyperpar$mean[2:3], fit_cure$summary.fixed$mean[-1]),
           smcure = c(-fit_smcure$b, fit_smcure$beta),
           row.names = c("beta1 (cure)", "beta2 (cure)", "TRT", "AGE", "SEX"))
```

                         INLA       smcure
    beta1 (cure) -1.141837954 -1.243960950
    beta2 (cure)  0.545481317  0.547657028
    TRT          -0.103788900 -0.146124711
    AGE          -0.006598813 -0.004855613
    SEX           0.129796691  0.081984744

The two fits agree on the treatment’s effect on the incidence; the
incidence’s intercept and the latency’s coefficients differ by up to
half a posterior standard deviation, as do the latency’s baselines.

## Ignoring the cure

A Weibull model without a cure fraction must explain the plateaus by its
shape and by the treatment’s effect on the hazard:

``` r
fit_weibull <- inla(inla.surv(FAILTIME, FAILCENS) ~ TRT + AGE + SEX, family = "weibullsurv", data = e1684,
                    control.compute = compute)
fit_weibull$summary.fixed[, 1:5]
```

                        mean          sd   0.025quant     0.5quant  0.975quant
    (Intercept) -0.646275312 0.121688364 -0.885272396 -0.646140672 -0.40804368
    TRT         -0.380369994 0.143645465 -0.662043477 -0.380370351 -0.09869448
    AGE          0.006880221 0.005296828 -0.003507082  0.006880482  0.01726604
    SEX         -0.001763951 0.146798917 -0.289622099 -0.001763940  0.28609413

``` r
fit_weibull$summary.hyperpar[, 1:5]
```

                                         mean         sd 0.025quant  0.5quant
    alpha parameter for weibullsurv 0.6064378 0.03488939  0.5398709 0.6058227
                                    0.975quant
    alpha parameter for weibullsurv  0.6765777

Its shape is much smaller, a hazard that falls steeply, and the
treatment now lowers the hazard of all patients, by about a third, as
Gómez-Rubio (2020) found: the effect that the cure model gives the
incidence moves to the latency. DIC and WAIC prefer the cure model by
about 62, smaller being better (Spiegelhalter et al. 2002; Watanabe
2010):

``` r
criteria <- function(fits) sapply(fits, function(f) c(DIC = f$dic$dic, WAIC = f$waic$waic))
criteria(list("mixture cure" = fit_cure, Weibull = fit_weibull))
```

         mixture cure  Weibull
    DIC      769.2440 831.5841
    WAIC     770.0237 832.1626

## The defective Gompertz model

The defective Gompertz model needs no incidence model: one linear
predictor, $\log \lambda_i = \eta_i$, gives both the timing of the
events and, through $p_i = e^{\lambda_i / \alpha}$, the cure fraction
(Rustand et al. 2026, sec. 2.7.2). Its family is `dgompertzsurv`, whose
$\alpha$ has R-INLA’s default prior, normal with precision 10; with time
in years it is vague:

``` r
fit_gompertz <- inla(inla.surv(FAILTIME, FAILCENS) ~ TRT + AGE + SEX, family = "dgompertzsurv", data = e1684,
                     control.compute = compute)
fit_gompertz$summary.fixed[, 1:5]
```

                        mean          sd   0.025quant     0.5quant  0.975quant
    (Intercept) -0.101068346 0.132469837 -0.361332206 -0.100881986  0.15809454
    TRT         -0.356917800 0.143551238 -0.638406788 -0.356918064 -0.07542731
    AGE          0.005020297 0.005305732 -0.005384062  0.005020417  0.01542397
    SEX         -0.023381821 0.146769624 -0.311182857 -0.023381695  0.26441850

``` r
fit_gompertz$summary.hyperpar[, 1:5]
```

                                             mean         sd 0.025quant   0.5quant
    alpha parameter for dGompertz-surv -0.6106879 0.05987448 -0.7314595 -0.6094243
                                       0.975quant
    alpha parameter for dGompertz-surv -0.4968269

$\alpha$ is negative, with a 95% credible interval from $-0.73$ to
$-0.50$: the hazard falls by about half every year, and the data support
a cure fraction. The cure fractions of the two arms, again for a man of
average age:

``` r
set.seed(20261204)
samples_gompertz <- inla.posterior.sample(4000, fit_gompertz, seed = 20261204)
gompertz_cure <- function(sample, trt) {
    lambda <- exp(sample$latent["(Intercept):1", 1] + trt * sample$latent["TRT:1", 1])
    exp(lambda / sample$hyperpar[["alpha parameter for dGompertz-surv"]])
}
gompertz_cured <- data.frame(observation = sapply(samples_gompertz, gompertz_cure, trt = 0),
                             interferon = sapply(samples_gompertz, gompertz_cure, trt = 1))
t(sapply(gompertz_cured, function(p) c(mean = mean(p), quantile(p, c(0.025, 0.975)))))
```

                     mean      2.5%     97.5%
    observation 0.2261957 0.1502481 0.3047967
    interferon  0.3535669 0.2680972 0.4417110

They are close to the mixture model’s, and DIC and WAIC prefer the
defective Gompertz model, with fewer parameters:

``` r
criteria(list("mixture cure" = fit_cure, "defective Gompertz" = fit_gompertz))
```

         mixture cure defective Gompertz
    DIC      769.2440           759.8869
    WAIC     770.0237           760.2135

## Allogeneic and autologous transplants

In the bone marrow transplant study, 91 patients with refractory acute
lymphoblastic leukaemia received marrow from a matched sibling
(allogeneic, `TRT` = 0, 46 patients) or their own marrow, purged of
leukaemic cells (autologous, `TRT` = 1, 45 patients; smcure’s
documentation says 44) (Kersey et al. 1987). `Time` is the time to death
or censoring, in days, and `Status` 1 for a death.

``` r
table(transplant = bmt$TRT, death = bmt$Status)
```

              death
    transplant  0  1
             0 13 33
             1  9 36

The autologous transplants caused fewer deaths soon after the
transplant, but relapses came sooner (Kersey et al. 1987), so that the
Kaplan–Meier estimates cross in the first months. A mixture cure model
with the transplant in both parts separates its effect on the cure from
its effect on the time to death of the uncured:

``` r
fit_bmt <- inla(inla.surv(Time, Status, cure = cbind(1, TRT)) ~ TRT, family = "weibullsurv", data = bmt,
                control.family = cure_priors, control.inla = list(cmin = 0), control.compute = compute)
fit_bmt$summary.hyperpar[, 1:5]
```

                                          mean        sd 0.025quant   0.5quant
    alpha parameter for weibullsurv  1.1018863 0.1112497  0.9100781  1.0928425
    beta1 for Weibull-Cure          -0.9913438 0.3398053 -1.6660043 -0.9893988
    beta2 for Weibull-Cure          -0.4001078 0.5043013 -1.3887317 -0.4015438
                                    0.975quant
    alpha parameter for weibullsurv  1.3470595
    beta1 for Weibull-Cure          -0.3280742
    beta2 for Weibull-Cure           0.5968841

``` r
fit_bmt$summary.fixed[, 1:5]
```

                      mean        sd 0.025quant   0.5quant 0.975quant
    (Intercept) -6.0464088 0.5920867 -7.3265864 -5.9810706  -5.073618
    TRT          0.7155527 0.2547874  0.2168374  0.7152485   1.215952

The cure probabilities, about 27% after an allogeneic transplant and 20%
after an autologous one, are those that Kersey et al. (1987) estimated,
and among the uncured the hazard of death after an autologous transplant
is about twice as high, $e^{0.72}$:

``` r
set.seed(20261204)
theta_bmt <- inla.hyperpar.sample(4000, fit_bmt)
bmt_cured <- data.frame(allogeneic = plogis(theta_bmt[, "beta1 for Weibull-Cure"]),
                        autologous = plogis(theta_bmt[, "beta1 for Weibull-Cure"] +
                                            theta_bmt[, "beta2 for Weibull-Cure"]))
t(sapply(bmt_cured, function(p) c(mean = mean(p), quantile(p, c(0.025, 0.975)))))
```

                    mean      2.5%     97.5%
    allogeneic 0.2763651 0.1625646 0.4222132
    autologous 0.2050869 0.1063368 0.3364411

``` r
set.seed(20261204)
samples_bmt <- inla.posterior.sample(1000, fit_bmt, seed = 20261204)
years <- seq(0, 2000, by = 10)
bmt_curves <- rbind(curve_summary(sapply(samples_bmt, population_survival, trt = 0), "allogeneic"),
                    curve_summary(sapply(samples_bmt, population_survival, trt = 1), "autologous"))
km_bmt <- km_curves(survfit(Surv(Time, Status) ~ TRT, data = bmt), c("allogeneic", "autologous"))
ggplot(bmt_curves, aes(time, mean, colour = group, fill = group)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.2, colour = NA) +
    geom_line() +
    geom_step(aes(time, survival), data = km_bmt, linetype = "dashed") +
    labs(x = "days", y = "survival", colour = "transplant", fill = "transplant") +
    theme_minimal()
```

<div id="fig-bmt">

![](39_cure_models_files/figure-commonmark/fig-bmt-1.svg)

Figure 3: Survival after allogeneic and autologous transplants:
posterior means and 95% credible intervals of the mixture cure model,
and Kaplan–Meier estimates (steps).

</div>

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the models with the forked
build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variable `INLA_FORK_LIB` (see the vignettes’ README),
and writes the summaries of both builds’ fits for the Julia vignette’s
comparison, with smcure’s estimates.

``` r
source("../../rinla_builds.R")
official_fits <- list(cure = fit_cure, weibull = fit_weibull, gompertz = fit_gompertz, bmt = fit_bmt)
write_rinla_results(official_fits, "official")
jsonlite::write_json(list(name = c("beta1 for Weibull-Cure", "beta2 for Weibull-Cure", "TRT", "AGE", "SEX"),
                          estimate = c(-fit_smcure$b, fit_smcure$beta)),
                     "results_smcure.json", auto_unbox = TRUE, digits = I(17), pretty = TRUE)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(e1684, bmt) {
    vague <- list(prior = "normal", param = c(0, 0.01))
    cure_priors <- list(hyper = list(beta1 = vague, beta2 = vague))
    compute <- list(dic = TRUE, waic = TRUE, config = TRUE)
    fits <- list(
        cure = inla(inla.surv(FAILTIME, FAILCENS, cure = cbind(1, TRT)) ~ TRT + AGE + SEX, family = "weibullsurv",
                    data = e1684, control.family = cure_priors, control.inla = list(cmin = 0),
                    control.compute = compute),
        weibull = inla(inla.surv(FAILTIME, FAILCENS) ~ TRT + AGE + SEX, family = "weibullsurv", data = e1684,
                       control.compute = compute),
        gompertz = inla(inla.surv(FAILTIME, FAILCENS) ~ TRT + AGE + SEX, family = "dgompertzsurv", data = e1684,
                        control.compute = compute),
        bmt = inla(inla.surv(Time, Status, cure = cbind(1, TRT)) ~ TRT, family = "weibullsurv", data = bmt,
                   control.family = cure_priors, control.inla = list(cmin = 0), control.compute = compute))
    list(fits = fits, build = rinla_build())
}, e1684 = e1684, bmt = bmt)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood,
the DIC and the WAIC, and the largest differences in the posterior means
and standard deviations of the fixed effects and hyperparameters, in
units of the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]), "DIC" = a$dic$dic - b$dic$dic,
      "WAIC" = a$waic$waic - b$waic$waic,
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         |     cure |  weibull | gompertz |      bmt |
|:------------------------|---------:|---------:|---------:|---------:|
| log marginal likelihood |  3.4e+00 |  3.4e+00 | -1.1e-08 |  3.4e+00 |
| DIC                     | -2.2e-06 |  2.5e-07 | -4.4e-08 |  2.8e-02 |
| WAIC                    | -2.2e-06 | -5.1e-07 | -5.8e-08 | -9.5e-03 |
| fixed effects (sd)      |  9.2e-06 |  1.9e-08 |  7.1e-09 |  7.2e-03 |
| hyperparameters (sd)    |  3.0e-06 |  5.3e-09 |  1.9e-09 |  4.6e-03 |

The models of the E1684 data differ only in their last digits, and in
the log marginal likelihoods of the Weibull models, which are higher by
$\lambda - \log \lambda \approx 3.39$, for the PC prior’s rate
$\lambda = 5$: the official build’s PC prior on the Weibull shape adds
$\lambda$ where its density has $\log \lambda$ ([R-INLA bug
029](https://github.com/ecorecipes/r-inla/tree/fix/029-pc-alphaw-lambda-not-log-lambda)).
As refits with the official program plus one fix show, the transplant
model differs by up to 7e-3 posterior standard deviations, and its DIC
by 0.03, through the fix of the line searches of R-INLA’s optimiser of
the hyperparameters, which took the maximum of a concave fit as their
step ([R-INLA bug
120](https://github.com/ecorecipes/r-inla/tree/fix/120-robust-line-minimum-concave)).

Without `cmin = 0`, the two builds’ fits of the mixture cure model of
the E1684 data differ by 0.07 posterior standard deviations: the
official macOS build takes the adaptive steps of its finite differences
that other builds take only for `cmin = Inf`, which matters where a
log-likelihood is not concave, as here ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)).
With age and sex in the incidence too, the two builds’ fits differ by up
to 2 posterior standard deviations, with or without the bound.

## Summary

In this vignette we:

1.  Read the E1684 melanoma trial and the bone marrow transplant data,
    whose Kaplan–Meier estimates level off.
2.  Fitted a mixture cure model, with a logistic incidence and a Weibull
    latency, through the `cure` argument of `inla.surv`, with vague
    priors on the incidence’s coefficients.
3.  Computed the posteriors of the cure probabilities and of the
    population’s survival functions from posterior samples.
4.  Compared the fit with smcure’s semiparametric EM fit.
5.  Showed how a Weibull model without a cure fraction moves the
    treatment’s effect to the hazard.
6.  Fitted a defective Gompertz model, whose negative shape gives a cure
    fraction, and compared the models with DIC and WAIC.
7.  Separated the effects of two kinds of bone marrow transplant on the
    cure and on the time to death of the uncured.
8.  Refitted the models with R-INLA’s forked build, and named the fixes
    behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-alvares2024bayesian" class="csl-entry">

Alvares, Danilo, Janet van Niekerk, Elias Teixeira Krainski, Håvard Rue,
and Denis Rustand. 2024. “Bayesian Survival Analysis with INLA.”
*Statistics in Medicine* 43 (20): 3975–4010.
<https://doi.org/10.1002/sim.10160>.

</div>

<div id="ref-cai2012smcure" class="csl-entry">

Cai, Chao, Yubo Zou, Yingwei Peng, and Jiajia Zhang. 2012.
“<span class="nocase">smcure</span>: An
<span class="nocase">R-package</span> for Estimating Semiparametric
Mixture Cure Models.” *Computer Methods and Programs in Biomedicine* 108
(3): 1255–60. <https://doi.org/10.1016/j.cmpb.2012.08.013>.

</div>

<div id="ref-farewell1982use" class="csl-entry">

Farewell, V. T. 1982. “The Use of Mixture Models for the Analysis of
Survival Data with Long-Term Survivors.” *Biometrics* 38 (4): 1041–46.
<https://doi.org/10.2307/2529885>.

</div>

<div id="ref-gieser1998modelling" class="csl-entry">

Gieser, Peter W., Myron N. Chang, P. V. Rao, Jonathan J. Shuster, and
Jeanette Pullen. 1998. “Modelling Cure Rates Using the Gompertz Model
with Covariate Information.” *Statistics in Medicine* 17 (8): 831–39.
[https://doi.org/10.1002/(SICI)1097-0258(19980430)17:8\<831::AID-SIM790\>3.0.CO;2-G](https://doi.org/10.1002/(SICI)1097-0258(19980430)17:8<831::AID-SIM790>3.0.CO;2-G).

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-kersey1987comparison" class="csl-entry">

Kersey, John H., Daniel Weisdorf, Mark E. Nesbit, et al. 1987.
“Comparison of Autologous and Allogeneic Bone Marrow Transplantation for
Treatment of High-Risk Refractory Acute Lymphoblastic Leukemia.” *New
England Journal of Medicine* 317 (8): 461–67.
<https://doi.org/10.1056/NEJM198708203170801>.

</div>

<div id="ref-kirkwood1996interferon" class="csl-entry">

Kirkwood, J M, M H Strawderman, M S Ernstoff, T J Smith, E C Borden, and
R H Blum. 1996. “Interferon Alfa-2b Adjuvant Therapy of High-Risk
Resected Cutaneous Melanoma: The Eastern Cooperative Oncology Group
Trial EST 1684.” *Journal of Clinical Oncology* 14 (1): 7–17.
<https://doi.org/10.1200/JCO.1996.14.1.7>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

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

<div id="ref-rue2017bayesian" class="csl-entry">

Rue, Håvard, Andrea Riebler, Sigrunn H. Sørbye, Janine B. Illian, Daniel
P. Simpson, and Finn K. Lindgren. 2017. “Bayesian Computing with INLA: A
Review.” *Annual Review of Statistics and Its Application* 4 (1):
395–421. <https://doi.org/10.1146/annurev-statistics-060116-054045>.

</div>

<div id="ref-rustand2026bayesian" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Krainski, and Håvard Rue. 2026.
*Bayesian Survival, Longitudinal, and Joint Models with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781003646822>.

</div>

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

</div>

<div id="ref-watanabe2010asymptotic" class="csl-entry">

Watanabe, Sumio. 2010. “Asymptotic Equivalence of Bayes Cross Validation
and Widely Applicable Information Criterion in Singular Learning
Theory.” *Journal of Machine Learning Research* 11 (116): 3571–94.
<https://jmlr.org/papers/v11/watanabe10a.html>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
