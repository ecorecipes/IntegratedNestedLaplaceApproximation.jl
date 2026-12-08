# Marginal likelihood, DIC, WAIC, CPO and PIT in R-INLA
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
- [Official and forked R-INLA](#official-and-forked-r-inla)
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
Held et al. (2010). It fits the models with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2026), an R
(R Core Team 2026) package, and draws the figures with ggplot2 (Wickham
2016). The [Julia vignette](../09_model_criteria.qmd) fits the same
models with IntegratedNestedLaplaceApproximation.jl (Frost 2026) in
Julia (Bezanson et al. 2017).

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(ggplot2)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. TAUCS also
avoids the expired evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The epilepsy data have a row for each of 59 patients at each of 4
visits: the number of seizures `y` in the two weeks before the visit,
the treatment, the baseline count, the age, the visit, the patient `Ind`
and the observation `rand`, with the centred covariates of R-INLA’s
version of the example (`ClBase4`, `CTrt`, `CBT`, `ClAge`, `CV4`; see
the [posterior marginals
vignette](../../04_posterior_marginals/R/04_posterior_marginals.qmd)):

``` r
epil <- read.csv("../epil.csv")
head(epil, 5)
```

      y Trt Base Age V4 rand Ind       CTrt    ClBase4   CV4      ClAge        CBT
    1 5   0   11  31  0    1   1 -0.5254237 -0.7563538 -0.25 0.11420370 -0.0194524
    2 3   0   11  31  0    2   1 -0.5254237 -0.7563538 -0.25 0.11420370 -0.0194524
    3 3   0   11  31  0    3   1 -0.5254237 -0.7563538 -0.25 0.11420370 -0.0194524
    4 3   0   11  31  1    4   1 -0.5254237 -0.7563538  0.75 0.11420370 -0.0194524
    5 3   0   11  30  0    5   2 -0.5254237 -0.7563538 -0.25 0.08141387 -0.0194524

The SIDS data have a row for each of North Carolina’s 100 counties: the
births in 1974–78, the sudden infant deaths among them, the non-white
births, their proportion `nonwhite_prop`, and the expected deaths, the
births times the state’s rate (Symons et al. 1983; Cressie and Chan
1989; Bivand et al. 2026):

``` r
sids <- read.csv("../sids.csv")
head(sids, 5)
```

           county   id births deaths nonwhite nonwhite_prop  expected
    1        Ashe 1825   1091      1       10   0.009165903 2.2053964
    2   Alleghany 1827    487      0       10   0.020533881 0.9844437
    3       Surry 1828   3188      5      208   0.065244668 6.4443663
    4   Currituck 1831    508      1      123   0.242125984 1.0268940
    5 Northampton 1832   1421      9     1066   0.750175932 2.8724732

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
parameter of the likelihood. `control.compute` asks for the criteria;
`po` gives the predictive ordinates $\pi(y_i \mid y)$:

``` r
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
fixed <- y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, model = "iid", hyper = pc)
full <- update(fixed, . ~ . + f(rand, model = "iid", hyper = pc))
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE, po = TRUE)
```

## Fitting the model

``` r
fit <- inla(full, family = "poisson", data = epil, control.predictor = list(compute = TRUE),
            control.compute = criteria)
summary(fit)
```

    Time used:
        Pre = 1.14, Running = 1.36, Post = 0.078, Total = 2.59 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept)  1.574 0.076      1.422    1.575      1.723  1.575   0
    ClBase4      0.881 0.135      0.614    0.881      1.147  0.881   0
    CTrt        -0.335 0.153     -0.637   -0.335     -0.037 -0.335   0
    CBT          0.351 0.209     -0.061    0.351      0.764  0.351   0
    ClAge        0.486 0.358     -0.221    0.487      1.187  0.487   0
    CV4         -0.104 0.086     -0.272   -0.104      0.065 -0.104   0

    Random effects:
      Name    Model
        Ind IID model
       rand IID model

    Model hyperparameters:
                       mean   sd 0.025quant 0.5quant 0.975quant mode
    Precision for Ind  4.49 1.25       2.55     4.32       7.41 4.00
    Precision for rand 8.20 1.98       5.02     7.97      12.76 7.50

    Deviance Information Criterion (DIC) ...............: 1162.51
    Deviance Information Criterion (DIC, saturated) ....: 396.48
    Effective number of parameters .....................: 121.66

    Watanabe-Akaike information criterion (WAIC) ...: 1154.87
    Effective number of parameters .................: 86.78

    Marginal log-Likelihood:  -658.33 
    CPO, PIT is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects

``` r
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

### Hyperparameters

``` r
fit$summary.hyperpar
```

                           mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for Ind  4.492082 1.244701   2.551704 4.323298   7.412555 4.000522
    Precision for rand 8.202809 1.979674   5.015956 7.965824  12.762829 7.504209

### Random effects

The patient effects have a larger standard deviation than the
observation effects; the first patients’:

``` r
head(fit$summary.random$Ind, 5)
```

      ID       mean        sd 0.025quant   0.5quant 0.975quant       mode
    1  1 0.08102400 0.2890272 -0.4848731 0.08042979  0.6502690 0.08042290
    2  2 0.04766902 0.2885084 -0.5178794 0.04731531  0.6152082 0.04731069
    3  3 0.27502407 0.3250987 -0.3587317 0.27325985  0.9186123 0.27321806
    4  4 0.12235930 0.3084830 -0.4811569 0.12145493  0.7309370 0.12143902
    5  5 0.01285982 0.2619753 -0.5015677 0.01270055  0.5281832 0.01269902
               kld
    1 4.620922e-09
    2 3.911684e-09
    3 1.275586e-08
    4 8.363406e-09
    5 1.000631e-08

### Fitted values

``` r
head(fit$summary.fitted.values, 4)
```

                             mean       sd 0.025quant 0.5quant 0.975quant     mode
    fitted.Predictor.001 4.186811 1.477874   2.021529 3.946717   7.735234 3.510747
    fitted.Predictor.002 3.535197 1.292999   1.654034 3.321363   6.649104 2.934955
    fitted.Predictor.003 3.535197 1.292999   1.654034 3.321363   6.649104 2.934955
    fitted.Predictor.004 3.270946 1.223947   1.505418 3.064091   6.229696 2.692237

## The criteria

The log marginal likelihood, DIC with its effective number of parameters
$p_D$, and WAIC with its $p_W$:

``` r
c(mlik = fit$mlik[1, 1], DIC = fit$dic$dic, p_D = fit$dic$p.eff, WAIC = fit$waic$waic,
  p_W = fit$waic$p.eff)
```

    mlik.log marginal-likelihood (integration) 
                                    -658.75479 
                                           DIC 
                                    1162.51077 
                                           p_D 
                                     121.66127 
                                          WAIC 
                                    1154.87057 
                                           p_W 
                                      86.78116 

The model has 6 fixed effects, 59 patient effects and 236 observation
effects, but the data determine far fewer: $p_D$ is about 122 and $p_W$
about 87. On their own the criteria say little; they compare models of
the same data (below).

The CPO of each observation is its predictive density given the others.
The smallest flag observations that the model predicts badly, and the
logarithmic score sums them:

``` r
epil$cpo <- fit$cpo$cpo
epil$pit <- fit$cpo$pit
c(log_score = -sum(log(fit$cpo$cpo)), failures = sum(fit$cpo$failure > 0))
```

    log_score  failures 
     1358.745   160.000 

``` r
head(epil[order(epil$cpo), c("Ind", "y", "Base", "cpo", "pit")], 5)
```

        Ind  y Base          cpo          pit
    221  56  1   22 5.702302e-06 6.502402e-06
    97   25 18   55 7.888485e-06 1.716605e-05
    32    8 12   52 1.337369e-05 2.866633e-05
    210  53 11   56 1.422496e-05 3.164097e-05
    59   15 10   87 1.588832e-05 3.523380e-05

The fit flags 160 of the 236 CPOs as failures, values that it could not
compute reliably, so neither these small CPOs nor the logarithmic score
can be trusted.

## Refitting the CPOs

INLA computes the CPOs from the fit to all the data, by dividing each
observation’s likelihood out of the posterior of its linear predictor
(Held et al. 2010). That works when an observation has little influence
on its own predictor. Here each count has an effect of its own,
$e_{jk}$, which it dominates: leaving the count out returns the effect
to its prior, and the result depends on the tails of the approximation,
where it is least accurate.

`inla.cpo()` refits the model without each flagged observation, and
computes its CPO and PIT from the refit. With `force = TRUE` it refits
the model without each of the 236 observations in turn. In R-INLA’s
official build, `inla.cpo()` does not work in the default compact mode:
its program ignores the request to leave the observation out, so each
refit is another fit to all the data (a bug fixed in the forked build;
see the last section). Its classic mode refits correctly, so here the
refits start from a fit in classic mode:

``` r
fit_classic <- inla(full, family = "poisson", data = epil, control.predictor = list(compute = TRUE),
                    control.compute = criteria, inla.mode = "classic")
refit <- inla.cpo(fit_classic, force = TRUE, verbose = FALSE)
c(log_score = -sum(log(refit$cpo$cpo)), failures = sum(refit$cpo$failure > 0))
```

    log_score  failures 
     615.2981    0.0000 

The refitted CPOs of the five observations above are hundreds to
thousands of times larger:

``` r
epil$cpo_refit <- refit$cpo$cpo
head(epil[order(epil$cpo), c("Ind", "y", "Base", "cpo", "cpo_refit")], 5)
```

        Ind  y Base          cpo   cpo_refit
    221  56  1   22 5.702302e-06 0.002489657
    97   25 18   55 7.888485e-06 0.021077348
    32    8 12   52 1.337369e-05 0.030177948
    210  53 11   56 1.422496e-05 0.044723559
    59   15 10   87 1.588832e-05 0.044566219

The flags do not catch every poor value: the CPOs that were not flagged
change too, by the factors in this range:

``` r
flagged <- fit$cpo$failure > 0
range(refit$cpo$cpo[!flagged] / fit$cpo$cpo[!flagged])
```

    [1] 2.765148e-02 3.144021e+03

Some of the CPOs that were not flagged fall by a factor of up to about
36, and others rise by a factor of up to about 3000. The refits remove
the failures, and the logarithmic score falls from 1359 to 615. From
here on, the CPO and PIT values of this model are the refitted ones.

## Calibration

For a well-calibrated model of a continuous response the PIT values are
uniform. For a count, the predictive distribution function jumps at the
observed value, from $P(Y_i < y_i \mid y_{-i})$, which is
$\text{PIT}_i - \text{CPO}_i$, to $\text{PIT}_i$. The non-randomised PIT
histogram of Czado et al. (2009) spreads each observation uniformly over
its jump; for a well-calibrated model it is flat, at height 1. For the
model with the observation effect the histogram uses the refitted
values:

``` r
fit_patient <- inla(fixed, family = "poisson", data = epil, control.predictor = list(compute = TRUE),
                    control.compute = criteria)
pit_histogram <- function(f, model, bins = 10) {
    below <- f$cpo$pit - f$cpo$cpo
    mean_pit <- sapply(seq(0, 1, length.out = bins + 1),
                       function(u) mean(pmin(pmax((u - below) / f$cpo$cpo, 0), 1)))
    data.frame(model = model, pit = (seq_len(bins) - 0.5) / bins, height = bins * diff(mean_pit))
}
pits <- rbind(pit_histogram(fit_patient, "patient effect"),
              pit_histogram(refit, "patient and observation effects"))
pits$model <- factor(pits$model, levels = unique(pits$model))
ggplot(pits, aes(pit, height)) +
    geom_col(width = 0.1, colour = "white") +
    geom_hline(yintercept = 1, linetype = "dashed") +
    facet_wrap(~model) +
    labs(x = "PIT", y = "relative frequency") +
    theme_minimal()
```

<div id="fig-pit">

![](09_model_criteria_files/figure-commonmark/fig-pit-1.svg)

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

``` r
fit_nb <- inla(fixed, family = "nbinomial", data = epil, control.predictor = list(compute = TRUE),
               control.compute = criteria)
fit_refit <- fit
fit_refit$cpo <- refit$cpo
compare <- function(fits) data.frame(mlik = sapply(fits, function(f) f$mlik[1, 1]),
                                     DIC = sapply(fits, function(f) f$dic$dic),
                                     WAIC = sapply(fits, function(f) f$waic$waic),
                                     log_score = sapply(fits, function(f) -sum(log(f$cpo$cpo))))
cbind(model = c("Poisson, patient effect", "Poisson, patient and observation effects",
                "negative binomial, patient effect"),
      compare(list(fit_patient, fit_refit, fit_nb)))
```

                                         model      mlik      DIC     WAIC
    1                  Poisson, patient effect -696.5018 1260.833 1388.325
    2 Poisson, patient and observation effects -658.7548 1162.511 1154.871
    3        negative binomial, patient effect -659.1223 1224.082 1225.179
      log_score
    1  666.1971
    2  615.2981
    3  615.3704

Every criterion ranks the Poisson model with the patient effect alone
last. The other two are close by their marginal likelihoods, which
differ by 0.4 (a Bayes factor of about 1.4), and by their logarithmic
scores, which differ by less than 0.2, but DIC and WAIC favour the
observation effect by about 60 and 70. These two do not compare like
with like. The observation effects are part of the Poisson model’s
latent field, so its DIC and WAIC measure how well it predicts each
count given that count’s own effect, while the negative binomial
likelihood averages over the overdispersion (Millar 2009). The refitted
CPOs integrate each count’s own effect out, as the negative binomial
likelihood does, and so compare the two fairly.

Gómez-Rubio (2020, sec. 2.4.5) compares two models of the SIDS counts in
the same way: a Poisson model with the expected deaths as offset and the
proportion of non-white births as covariate, without and with an iid
effect of the county:

``` r
sids_fits <- list(inla(deaths ~ nonwhite_prop, family = "poisson", data = sids, E = expected,
                       control.predictor = list(compute = TRUE), control.compute = criteria),
                  inla(deaths ~ nonwhite_prop + f(id, model = "iid"), family = "poisson", data = sids,
                       E = expected, control.predictor = list(compute = TRUE), control.compute = criteria))
cbind(model = c("Poisson", "Poisson, county effect"), compare(sids_fits))
```

                       model      mlik      DIC     WAIC log_score
    1                Poisson -226.1261 441.6218 442.7613  221.3927
    2 Poisson, county effect -227.2150 431.0403 437.1811  224.6981

Here the criteria disagree. DIC and WAIC favour the county effect, as
they favoured the observation effect of the seizure counts; with one
count per county, it too is an effect per observation. The marginal
likelihood favours the model without it, by a Bayes factor of about 3,
and so does the logarithmic score. Gómez-Rubio (2020), with an earlier
version of R-INLA, finds smaller differences in DIC and WAIC, and
prefers the simpler model.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the five models with the forked
build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variables `INLA_FORK_LIB` and `INLA_FORK_CALL` (see the
vignettes’ README), and writes the summaries of both builds’ fits for
the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(epil_patient = fit_patient, epil_full = fit, epil_nb = fit_nb,
                      sids = sids_fits[[1]], sids_county = sids_fits[[2]])
write_rinla_results(official_fits, "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(epil, sids) {
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE, po = TRUE)
    fixed <- y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, model = "iid", hyper = pc)
    full <- update(fixed, . ~ . + f(rand, model = "iid", hyper = pc))
    fit_model <- function(formula, family, data, ...) {
        inla(formula, family = family, data = data, ..., control.predictor = list(compute = TRUE),
             control.compute = criteria)
    }
    fits <- list(epil_patient = fit_model(fixed, "poisson", epil),
                 epil_full = fit_model(full, "poisson", epil),
                 epil_nb = fit_model(fixed, "nbinomial", epil),
                 sids = fit_model(deaths ~ nonwhite_prop, "poisson", sids, E = expected),
                 sids_county = fit_model(deaths ~ nonwhite_prop + f(id, model = "iid"), "poisson", sids,
                                         E = expected))
    patient_refit <- inla.cpo(fits$epil_patient, verbose = FALSE)
    list(fits = fits, patient_cpo = patient_refit$cpo$cpo, build = rinla_build())
}, epil = epil, sids = sids)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-53cccf2"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood,
DIC and WAIC, the largest differences in the posterior means and
standard deviations of the fixed effects and of the hyperparameters, in
units of the forked build’s posterior standard deviations, and the
largest relative difference in the CPO values:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "DIC" = a$dic$dic - b$dic$dic, "WAIC" = a$waic$waic - b$waic$waic,
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = if (NROW(b$summary.hyperpar) > 0)
          largest(a$summary.hyperpar, b$summary.hyperpar) else NA,
      "CPO (relative)" = max(abs(a$cpo$cpo / b$cpo$cpo - 1)))
})
knitr::kable(ifelse(is.na(differences), "", ifelse(abs(differences) >= 1, sprintf("%.0f", differences),
                                                     sprintf("%.1e", differences))), align = "r")
```

|                         | epil_patient | epil_full |  epil_nb |    sids | sids_county |
|:------------------------|-------------:|----------:|---------:|--------:|------------:|
| log marginal likelihood |     -1.8e-06 |  -2.5e-07 |  4.6e-05 | 7.0e-09 |    -1.1e-06 |
| DIC                     |      6.9e-05 |  -2.8e-05 | -4.7e-03 | 2.8e-08 |    -1.7e-06 |
| WAIC                    |      7.3e-05 |  -2.4e-05 | -1.9e-03 | 3.9e-08 |    -2.0e-06 |
| fixed effects (sd)      |      1.7e-05 |   3.5e-06 |  1.8e-04 | 2.1e-08 |     9.6e-06 |
| hyperparameters (sd)    |      9.9e-09 |   7.8e-06 |  4.9e-04 |         |     1.0e-05 |
| CPO (relative)          |      5.6e-06 |   2.3e-04 |  9.2e-04 | 1.4e-08 |     1.2e-04 |

The two builds agree to within $5 \times 10^{-4}$ posterior standard
deviations, their DIC and WAIC to within $5 \times 10^{-3}$, and their
CPOs to within a relative $10^{-3}$, all in the negative binomial model.
Fits with the official program plus single fixes, and with the forked
build before its latest fixes, show which fixes explain the differences:

- the fix of the step of the likelihoods’ curvatures ([R-INLA bug
  136](https://github.com/ecorecipes/r-inla/tree/fix/136-likelihood-derivative-step-rounding-noise))
  explains those of the negative binomial model, $4.9 \times 10^{-4}$
  posterior standard deviations in its precision, $4.7 \times 10^{-3}$
  in its DIC and a relative $9 \times 10^{-4}$ in its CPOs, and those of
  the other models’ log marginal likelihoods and of their
  hyperparameters, up to $10^{-5}$ posterior standard deviations;
- the fixes of the variational Bayes correction of the means (van
  Niekerk and Rue 2024), of its units ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
  and of its Newton steps’ matrix, which the official program forms
  before the iterations and never updates ([R-INLA bug
  137](https://github.com/ecorecipes/r-inla/tree/fix/137-vb-mean-correction-hessian-never-updated)),
  explain those of the fixed effects, fitted values and criteria of the
  Poisson models, up to $2 \times 10^{-5}$ posterior standard deviations
  and a relative $2.3 \times 10^{-4}$ in the CPOs;
- the fix of the skewness correction of the hyperparameters’ standard
  deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
  explains the rest, in the hyperparameters of the Poisson model with
  both effects, $7 \times 10^{-6}$ posterior standard deviations.

The forked build also flags the CPOs whose leave-one-out density the
regularisation of its division by the likelihood shapes ([R-INLA bug
138](https://github.com/ecorecipes/r-inla/tree/fix/138-cpo-regularised-density-bump-unflagged)),
and keeps their values. The numbers of CPO failures of the two builds:

``` r
sapply(names(official_fits), function(k) {
    c(official = sum(official_fits[[k]]$cpo$failure > 0), forked = sum(forked$fits[[k]]$cpo$failure > 0))
})
```

             epil_patient epil_full epil_nb sids sids_county
    official            3       160       0    0           0
    forked              4       236       1    0          60

The forked build also fixes `inla.cpo()` in compact mode ([R-INLA bug
095](https://github.com/ecorecipes/r-inla/tree/fix/095-inla-cpo-compact-mode)).
The model with the patient effect alone has three CPO failures in the
official build. Their CPOs from the official build’s fit, after its
`inla.cpo()`, and after the forked build’s:

``` r
patient_refit <- inla.cpo(fit_patient, verbose = FALSE)
failed <- which(fit_patient$cpo$failure > 0)
data.frame(observation = failed, fit = fit_patient$cpo$cpo[failed],
           official = patient_refit$cpo$cpo[failed], forked = forked$patient_cpo[failed])
```

      observation       fit  official    forked
    1         229 0.3330252 0.3330651 0.3396977
    2         230 0.3330252 0.3330651 0.3396977
    3         231 0.3330252 0.3330651 0.3396977

The official build’s values come from another fit to all the data, and
differ from the fit’s only in the fifth digit; the forked build’s come
from fits without each observation.

## Summary

In this vignette we:

1.  Fitted a Poisson model with patient and observation effects to
    counts of epileptic seizures, with the marginal likelihood, DIC,
    WAIC, CPO and PIT.
2.  Read the effective numbers of parameters of DIC and WAIC, the
    logarithmic score and the CPO failures.
3.  Refitted the model without each observation in turn, with
    `inla.cpo()` in classic mode, as its CPOs from the fit were
    unreliable.
4.  Checked the calibration of two models with non-randomised PIT
    histograms.
5.  Compared three models of the seizure counts, and two of the SIDS
    counts, by their criteria.
6.  Refitted the five models with the forked build of R-INLA, and named
    the fixes behind the differences.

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

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026.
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

<div id="ref-vanniekerk2024low" class="csl-entry">

Niekerk, Janet van, and Håvard Rue. 2024. “Low-Rank Variational Bayes
Correction to the Laplace Method.” *Journal of Machine Learning
Research* 25 (62): 1–25. <https://jmlr.org/papers/v25/21-1405.html>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
