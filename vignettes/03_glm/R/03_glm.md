# Generalised linear models: logistic and Poisson regression, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
  - [Low birth weights](#low-birth-weights)
  - [Sudden infant deaths in North
    Carolina](#sudden-infant-deaths-in-north-carolina)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
- [Choosing between models](#choosing-between-models)
  - [Odds ratios](#odds-ratios)
  - [Fitted probabilities](#fitted-probabilities)
- [Poisson regression with expected
  counts](#poisson-regression-with-expected-counts)
  - [Overdispersion](#overdispersion)
  - [Fitted relative rates](#fitted-relative-rates)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **generalised linear model** (GLM) relates a response from an
exponential family, such as a binary outcome or a count, to covariates
through a link function (McCullagh and Nelder 1989). For observation
$i$,

$$y_i \sim F(\mu_i), \qquad g(\mu_i) = \eta_i = \beta_0 + \sum_{j} \beta_j x_{ij},$$

where $\mu_i$ is the mean of $y_i$, $g$ is the link and $\eta_i$ the
linear predictor. **Logistic regression** has binary responses,
$y_i \sim \text{Bernoulli}(p_i)$, and the logit link,
$\eta_i = \log\{p_i/(1 - p_i)\}$. **Poisson regression** has counts,
$y_i \sim \text{Poisson}(E_i \theta_i)$, and the log link,
$\eta_i = \log\theta_i$, where $E_i$ is a known exposure, such as an
expected count, and $\theta_i$ a relative rate. In a Bayesian GLM the
coefficients have priors, and the posterior marginals of the
coefficients and of the fitted values take the place of the estimates
and standard errors of maximum likelihood.

| Term | Meaning |
|:---|:---|
| $y_i$ | a binary response or a count |
| $\eta_i$ | the linear predictor, on the scale of the link |
| $\beta_0$, $\beta_j$ | the intercept, and the coefficients of the covariates $x_{ij}$ |
| $p_i$ | a probability (logistic regression) |
| $E_i$, $\theta_i$ | an expected count and a relative rate (Poisson regression) |
| $u_i$ | an effect of observation $i$, for overdispersion |

The vignette follows the logistic regression of low birth weights of
Wang et al. (2018, ch. 4), with data from Hosmer et al. (2013), and the
Poisson regression of sudden infant deaths in North Carolina of
Gómez-Rubio (2020, sec. 2.3.2, §2.4.5), with data from Symons et al.
(1983) and Cressie and Chan (1989). The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and R (R Core
Team 2026), with figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../03_glm.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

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
them, so the last digits of its results vary from run to run. A tuning
step at start-up is timed even so; rarely, it changes the last digits of
a fit with many likelihood terms. TAUCS also avoids R-INLA’s default
solver, sTiles, whose evaluation licence has expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

### Low birth weights

The first data set records whether each of 189 babies born at the
Baystate Medical Center, Springfield, Massachusetts, in 1986 weighed
less than 2500 g at birth (`LOW`), with risk factors of their mothers
(Hosmer et al. 2013): age (`AGE`, years), weight at the last menstrual
period (`LWT`, pounds), race (`RACE`: 1 white, 2 black, 3 other),
smoking during the pregnancy (`SMOKE`), a history of hypertension
(`HT`), uterine irritability (`UI`) and the number of visits to a
physician in the first trimester (`FTV`). The data are distributed with
brinla (Faraway et al. 2023), the R package of Wang et al. (2018), under
the GNU General Public License, so they are not part of this repository:
this vignette reads them from brinla’s repository, at a fixed commit,
and writes the CSV file that the Julia vignette reads (render this
vignette first).

``` r
brinla <- "https://raw.githubusercontent.com/julianfaraway/brinla/80c4ea33c4319f194d9212e8b9dfde34396be662"
connection <- url(paste0(brinla, "/data/lowbwt.rda"), "rb")
compressed <- readBin(connection, "raw", 1e7)
close(connection)
load(rawConnection(memDecompress(compressed, "unknown")))
lowbwt[] <- lapply(lowbwt, function(x) as.integer(as.character(x)))
write.csv(lowbwt, "../lowbwt.csv", row.names = FALSE)
lowbwt$RACE <- factor(lowbwt$RACE)
head(lowbwt, 3)
```

      LOW AGE LWT RACE SMOKE HT UI FTV
    1   1  28 120    3     1  0  1   0
    2   1  29 130    1     0  0  1   2
    3   1  34 187    2     1  1  0   0

``` r
c(births = nrow(lowbwt), low = sum(lowbwt$LOW), smokers = sum(lowbwt$SMOKE))
```

     births     low smokers 
        189      59      74 

### Sudden infant deaths in North Carolina

The second records the births (`births`), the sudden infant deaths
(`deaths`) and the births to non-white mothers (`nonwhite`) in each of
the 100 counties of North Carolina in two periods, 1974–78 and 1979–84
(Symons et al. 1983; Cressie and Chan 1989). The data come from spData
(Bivand et al. 2026), and are exported, one row per county and period,
by the vignettes’ `export_data.R`, with the proportion of non-white
births (`nonwhite_prop`) and the expected deaths (`expected`), the
births times the rate of the whole state over both periods:

``` r
sids <- read.csv("../sids.csv")
head(sids, 3)
```

         county   id  period births deaths nonwhite nonwhite_prop  expected
    1      Ashe 1825 1974-78   1091      1       10   0.009165903 2.1795232
    2 Alleghany 1827 1974-78    487      0       10   0.020533881 0.9728944
    3     Surry 1828 1974-78   3188      5      208   0.065244668 6.3687626

``` r
c(deaths = sum(sids$deaths), births = sum(sids$births))
```

    deaths births 
      1503 752354 

## The model

The log odds of a low birth weight depend on the mother’s risk factors.
Race is a factor of three levels, coded by two indicators against white,
the baseline: `RACE2` for black and `RACE3` for other.

$$\text{logit}(p_i) = \beta_0 + \beta_1 \text{AGE}_i + \beta_2 \text{LWT}_i + \beta_3 \text{RACE2}_i
  + \beta_4 \text{RACE3}_i + \beta_5 \text{SMOKE}_i + \beta_6 \text{HT}_i + \beta_7 \text{UI}_i
  + \beta_8 \text{FTV}_i,$$

where $\text{LOW}_i \sim \text{Bernoulli}(p_i)$. R-INLA’s default priors
are vague: a flat prior on the intercept, and independent normal priors
of mean 0 and variance 1000 (precision 0.001) on the other coefficients.
The model has no hyperparameters.

``` r
formula_full <- LOW ~ AGE + LWT + RACE + SMOKE + HT + UI + FTV
```

## Fitting the model

A binary response is binomial with one trial, R-INLA’s default number of
trials. `control.compute` asks for the deviance information criterion
(DIC) (Spiegelhalter et al. 2002), the widely applicable information
criterion (WAIC) (Watanabe 2010; Gelman et al. 2014) and the conditional
predictive ordinates (CPO) (Held et al. 2010), which compare models
below:

``` r
compute <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
fit_full <- inla(formula_full, family = "binomial", data = lowbwt, control.compute = compute)
```

## Results

### Fixed effects

``` r
fit_full$summary.fixed
```

                       mean          sd  0.025quant    0.5quant   0.975quant
    (Intercept)  0.58065672 1.185325124 -1.74253783  0.58065672  2.903851276
    AGE         -0.02156238 0.035950868 -0.09202479 -0.02156238  0.048900029
    LWT         -0.01800498 0.006859151 -0.03144867 -0.01800498 -0.004561291
    RACE2        1.34724445 0.527505326  0.31335301  1.34724445  2.381135896
    RACE3        0.95829045 0.436214998  0.10332476  0.95829045  1.813256135
    SMOKE        1.08804530 0.395410962  0.31305405  1.08804530  1.863036545
    HT           2.01222774 0.694575791  0.65088421  2.01222774  3.373571276
    UI           0.93289534 0.448546316  0.05376071  0.93289534  1.812029962
    FTV          0.05112865 0.171986978 -0.28595963  0.05112865  0.388216937
                       mode          kld
    (Intercept)  0.58065672 8.468442e-19
    AGE         -0.02156238 0.000000e+00
    LWT         -0.01800498 5.726837e-17
    RACE2        1.34724445 0.000000e+00
    RACE3        0.95829045 0.000000e+00
    SMOKE        1.08804530 8.597599e-18
    HT           2.01222774 4.286404e-18
    UI           0.93289534 0.000000e+00
    FTV          0.05112865 0.000000e+00

With vague priors and no hyperparameters, the posterior means and
standard deviations are close to the maximum likelihood estimates and
standard errors of R’s `glm`:

``` r
fit_glm <- glm(formula_full, family = binomial, data = lowbwt)
data.frame(mean = fit_full$summary.fixed$mean, sd = fit_full$summary.fixed$sd, glm = coef(fit_glm),
           se = sqrt(diag(vcov(fit_glm))))
```

                       mean          sd         glm          se
    (Intercept)  0.58065672 1.185325124  0.45481245 1.185407237
    AGE         -0.02156238 0.035950868 -0.02050558 0.035952662
    LWT         -0.01800498 0.006859151 -0.01652405 0.006859658
    RACE2        1.34724445 0.527505326  1.28975584 0.527614670
    RACE3        0.95829045 0.436214998  0.91906824 0.436301131
    SMOKE        1.08804530 0.395410962  1.04159102 0.395478361
    HT           2.01222774 0.694575791  1.88506202 0.694814773
    UI           0.93289534 0.448546316  0.90414991 0.448602226
    FTV          0.05112865 0.171986978  0.05911925 0.171995642

The posterior standard deviations are almost the standard errors. The
posterior means differ from the estimates by up to about a fifth of a
posterior standard deviation (that of `LWT`): the posterior is slightly
skewed, so that its means differ from its mode, which, under vague
priors, is close to the maximum likelihood estimate. The fit’s Gaussian
approximation is centred at the mode, and its means are corrected by
variational Bayes (van Niekerk and Rue 2024), as in R-INLA.

The mother’s weight, race, smoking, hypertension and uterine
irritability are associated with a low birth weight: the 95% credible
intervals of their coefficients exclude 0. Those of her age and of her
visits to a physician are centred near 0.

## Choosing between models

Wang et al. (2018, ch. 4) drop the age and the visits, and compare the
two models by DIC. DIC and WAIC estimate how well a model would predict
new data, as the deviance of the fit plus a penalty for its effective
number of parameters; smaller is better. The CPO of an observation is
its predictive density given all the other observations, and the sum of
the logarithms of the CPOs, with its sign changed, is the logarithmic
score of leave-one-out cross-validation; smaller is better too.

``` r
fit_reduced <- inla(LOW ~ LWT + RACE + SMOKE + HT + UI, family = "binomial", data = lowbwt,
                    control.compute = compute)
criteria <- function(fits) {
    data.frame(model = names(fits), DIC = sapply(fits, function(f) f$dic$dic),
               WAIC = sapply(fits, function(f) f$waic$waic),
               log_score = sapply(fits, function(f) -sum(log(f$cpo$cpo))),
               mlik = sapply(fits, function(f) f$mlik[1, 1]), row.names = NULL)
}
criteria(list(full = fit_full, reduced = fit_reduced))
```

        model      DIC     WAIC log_score      mlik
    1    full 221.1745 222.0441  111.0617 -144.4359
    2 reduced 217.7868 218.3990  109.2218 -132.6081

All three prefer the reduced model, by about 3.4 (DIC), 3.6 (WAIC) and
1.8 (logarithmic score). The log marginal likelihood (`mlik`) prefers it
by far more, about 12: the vague prior of each coefficient spreads its
probability over values that the data rule out, which the marginal
likelihood penalises and the other criteria do not. Part III of the
vignettes, from [vignette
09](../../09_model_criteria/R/09_model_criteria.qmd) on, treats these
criteria in detail.

### Odds ratios

The exponential of a coefficient is an odds ratio. As the exponential is
increasing, the quantiles of an odds ratio are the exponentials of those
of the coefficient:

``` r
exp(fit_reduced$summary.fixed[-1, c("0.025quant", "0.5quant", "0.975quant")])
```

          0.025quant  0.5quant 0.975quant
    LWT     0.969155 0.9821636  0.9953467
    RACE2   1.415149 3.9317164 10.9235065
    RACE3   1.126025 2.6170955  6.0826242
    SMOKE   1.358087 2.9309950  6.3256138
    HT      1.862848 7.2123276 27.9237314
    UI      1.049545 2.5229588  6.0648370

Smoking multiplies the odds of a low birth weight by about 2.9 (95%
credible interval 1.4 to 6.3), and hypertension by about 7.2. Each pound
of the mother’s weight reduces the odds by about 1.8%.

### Fitted probabilities

The fitted values are the posterior summaries of the probabilities
$p_i$, on the scale of the response. For the first three births:

``` r
head(fit_reduced$summary.fitted.values, 3)
```

                              mean         sd 0.025quant  0.5quant 0.975quant
    fitted.Predictor.001 0.7083771 0.10843216 0.46710947 0.7205533  0.8835173
    fitted.Predictor.002 0.2316429 0.09088822 0.09091861 0.2192276  0.4408097
    fitted.Predictor.003 0.7442783 0.13514795 0.42493576 0.7683027  0.9370295
                              mode
    fitted.Predictor.001 0.7488206
    fitted.Predictor.002 0.1921917
    fitted.Predictor.003 0.8275993

To predict for mothers who are not in the data, add them with missing
responses: they do not change the fit, and their fitted values are
predictions. `control.predictor` with `link = 1` gives them the inverse
link of the (first) likelihood, so that they are probabilities. The new
mothers are white, without hypertension or uterine irritability, smokers
or not, and weigh from 80 to 250 pounds:

``` r
new_mothers <- expand.grid(LWT = seq(80, 250, by = 5), SMOKE = 0:1)
new_mothers <- data.frame(LOW = NA, AGE = NA, LWT = new_mothers$LWT, RACE = factor(1, levels = 1:3),
                          SMOKE = new_mothers$SMOKE, HT = 0, UI = 0, FTV = NA)
fit_predict <- inla(LOW ~ LWT + RACE + SMOKE + HT + UI, family = "binomial", data = rbind(lowbwt, new_mothers),
                    control.predictor = list(compute = TRUE, link = 1))
predicted <- cbind(new_mothers, fit_predict$summary.fitted.values[nrow(lowbwt) + seq_len(nrow(new_mothers)), ])
predicted[predicted$LWT == 120, c("LWT", "SMOKE", "mean", "0.025quant", "0.975quant")]
```

                         LWT SMOKE      mean 0.025quant 0.975quant
    fitted.Predictor.198 120     0 0.1237226 0.05778131  0.2244898
    fitted.Predictor.233 120     1 0.2847429 0.17778387  0.4135899

``` r
predicted$smoking <- factor(predicted$SMOKE, labels = c("non-smoker", "smoker"))
ggplot(predicted, aes(LWT, mean, colour = smoking, fill = smoking)) +
    geom_ribbon(aes(ymin = `0.025quant`, ymax = `0.975quant`), alpha = 0.2, colour = NA) +
    geom_line() +
    labs(x = "mother's weight (pounds)", y = "probability of low birth weight", colour = NULL, fill = NULL) +
    theme_minimal()
```

<div id="fig-probability">

![](03_glm_files/figure-commonmark/fig-probability-1.svg)

Figure 1: Posterior mean probability of a low birth weight, with 95%
credible intervals, for white mothers without hypertension or uterine
irritability, by weight and smoking.

</div>

A white non-smoker of 120 pounds has a probability of about 0.12 of a
baby of low birth weight, and a smoker of the same weight one of about
0.28.

## Poisson regression with expected counts

The sudden infant deaths are counts, Poisson with mean $E_i\theta_i$,
where $E_i$ is the expected number of deaths of county and period $i$
and $\theta_i$ its relative rate, whose logarithm depends on the
proportion of non-white births and on the period (Gómez-Rubio 2020, sec.
2.3.2):

$$\text{deaths}_i \sim \text{Poisson}(E_i \theta_i), \qquad
\log\theta_i = \beta_0 + \beta_1\,\text{nonwhite\_prop}_i + \beta_2\,\text{period}_i,$$

with $\text{period}_i$ 1 in 1979–84 and 0 in 1974–78. The argument `E`
gives the expected counts, which enter the linear predictor as an
offset, $\log E_i$:

``` r
fit_poisson <- inla(deaths ~ nonwhite_prop + period, family = "poisson", E = expected, data = sids,
                    control.compute = compute)
fit_poisson$summary.fixed
```

                        mean         sd 0.025quant   0.5quant  0.975quant
    (Intercept)   -0.3710814 0.06534767 -0.4991605 -0.3710814 -0.24300236
    nonwhite_prop  1.1399266 0.14963218  0.8466529  1.1399266  1.43320030
    period1979-84 -0.0222986 0.05191746 -0.1240549 -0.0222986  0.07945775
                        mode kld
    (Intercept)   -0.3710814   0
    nonwhite_prop  1.1399266   0
    period1979-84 -0.0222986   0

The rate of sudden infant deaths rises with the proportion of non-white
births. The exponential of the coefficient is a rate ratio, between
counties with proportions of 1 and 0; that of a tenth of it is the rate
ratio of 10 percentage points:

``` r
exp(fit_poisson$summary.fixed["nonwhite_prop", c("0.025quant", "0.5quant", "0.975quant")] / 10)
```

                  0.025quant 0.5quant 0.975quant
    nonwhite_prop   1.088353 1.120744   1.154099

Each 10 percentage points of non-white births raise the rate by about
12%, while the rate hardly changed between the periods. Again `glm`,
with the logarithms of the expected counts as an offset, gives almost
the same estimates and standard errors:

``` r
fit_poisson_glm <- glm(deaths ~ nonwhite_prop + period + offset(log(expected)), family = poisson, data = sids)
data.frame(mean = fit_poisson$summary.fixed$mean, sd = fit_poisson$summary.fixed$sd,
           glm = coef(fit_poisson_glm), se = sqrt(diag(vcov(fit_poisson_glm))))
```

                        mean         sd         glm         se
    (Intercept)   -0.3710814 0.06534767 -0.37026145 0.06534773
    nonwhite_prop  1.1399266 0.14963218  1.14069256 0.14963297
    period1979-84 -0.0222986 0.05191746 -0.02246327 0.05191720

### Overdispersion

Under the Poisson model the variance of a count equals its mean. The
Pearson statistic, the sum of the squared differences between the counts
and their fitted means, each divided by the mean, should then be close
to the residual degrees of freedom. With the posterior means of the
rates, their ratio is

``` r
fitted_deaths <- sids$expected * fit_poisson$summary.fitted.values$mean
sum((sids$deaths - fitted_deaths)^2 / fitted_deaths) / (nrow(sids) - 3)
```

    [1] 1.626327

about 1.6: the counts vary more than the Poisson allows, as Cressie and
Chan (1989) found. A random effect for each observation,
$u_i \sim N(0, \tau_u^{-1})$, with R-INLA’s default log-gamma prior on
its precision $\tau_u$, allows for the extra variation (Gómez-Rubio
2020, sec. 2.3.2):

$$\log\theta_i = \beta_0 + \beta_1\,\text{nonwhite\_prop}_i + \beta_2\,\text{period}_i + u_i.$$

``` r
sids$obs <- seq_len(nrow(sids))
fit_overdispersed <- inla(deaths ~ nonwhite_prop + period + f(obs, model = "iid"), family = "poisson",
                          E = expected, data = sids, control.compute = compute)
fit_overdispersed$summary.fixed
```

                          mean         sd 0.025quant     0.5quant 0.975quant
    (Intercept)   -0.383736325 0.08389906 -0.5494829 -0.383366614 -0.2201026
    nonwhite_prop  1.155772992 0.18795470  0.7873691  1.155590441  1.5252162
    period1979-84 -0.001534288 0.07127556 -0.1412032 -0.001637877  0.1387207
                          mode          kld
    (Intercept)   -0.383368952 6.623685e-09
    nonwhite_prop  1.155590437 1.931285e-09
    period1979-84 -0.001638615 4.152786e-09

``` r
fit_overdispersed$summary.hyperpar
```

                          mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for obs 15.23916 5.116835   8.398765 14.23486   27.82449 12.71202

``` r
inla.emarginal(function(x) 1 / sqrt(x), fit_overdispersed$marginals.hyperpar[[1]])
```

    [1] 0.2656351

The standard deviation of the observations’ effects has a posterior mean
of about 0.27. The coefficients hardly change, but their posterior
standard deviations grow by about a quarter or more: the Poisson model
was overconfident.

``` r
criteria(list(Poisson = fit_poisson, overdispersed = fit_overdispersed))[, c("model", "DIC", "WAIC", "mlik")]
```

              model      DIC     WAIC      mlik
    1       Poisson 958.2215 961.4860 -490.6160
    2 overdispersed 904.4437 905.5114 -479.5185

DIC and WAIC prefer the model with the observations’ effects, by about
54 and 56, and so does the log marginal likelihood, by about 11.

> [!NOTE]
>
> The CPOs of this model are left out. Each count dominates its own
> effect, and the CPOs, computed from the fit to all the data, are then
> poor approximations: [vignette
> 09](../../09_model_criteria/R/09_model_criteria.qmd) explains why, and
> how to check them by refitting the model without each observation.

### Fitted relative rates

The fitted values of a Poisson model with `E` are the relative rates
$\theta_i$. Those of the Poisson model lie on one curve for each period.
The observations’ effects move each county’s rate from the curve towards
its ratio of observed to expected deaths, the more so where the expected
count, and so the information, is large:

``` r
sids$ratio <- sids$deaths / sids$expected
sids$poisson <- fit_poisson$summary.fitted.values$mean
sids$overdispersed <- fit_overdispersed$summary.fitted.values$mean
ggplot(sids, aes(nonwhite_prop)) +
    geom_point(aes(y = ratio), shape = 1, colour = "grey50") +
    geom_point(aes(y = overdispersed), shape = 4) +
    geom_line(aes(y = poisson), data = sids[sids$period == "1974-78", ]) +
    labs(x = "proportion of non-white births", y = "relative rate") +
    theme_minimal()
```

<div id="fig-rates">

![](03_glm_files/figure-commonmark/fig-rates-1.svg)

Figure 2: Ratios of observed to expected deaths (circles) and the
posterior mean relative rates of the model with the observations’
effects (crosses), against the proportion of non-white births, with the
Poisson model’s relative rate in 1974-78 (line).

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
comparison, with the estimates of `glm`.

``` r
source("../../rinla_builds.R")
official_fits <- list(full = fit_full, reduced = fit_reduced, poisson = fit_poisson,
                      overdispersed = fit_overdispersed)
write_rinla_results(official_fits, "official")
classical <- lapply(list(full = fit_glm, poisson = fit_poisson_glm), function(fit) {
    list(name = names(coef(fit)), coef = unname(coef(fit)), se = unname(sqrt(diag(vcov(fit)))))
})
jsonlite::write_json(classical, "results_glm.json", auto_unbox = TRUE, digits = I(17), pretty = TRUE)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(lowbwt, sids) {
    compute <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
    fits <- list(
        full = inla(LOW ~ AGE + LWT + RACE + SMOKE + HT + UI + FTV, family = "binomial", data = lowbwt,
                    control.compute = compute),
        reduced = inla(LOW ~ LWT + RACE + SMOKE + HT + UI, family = "binomial", data = lowbwt,
                       control.compute = compute),
        poisson = inla(deaths ~ nonwhite_prop + period, family = "poisson", E = expected, data = sids,
                       control.compute = compute),
        overdispersed = inla(deaths ~ nonwhite_prop + period + f(obs, model = "iid"), family = "poisson",
                             E = expected, data = sids, control.compute = compute))
    list(fits = fits, build = rinla_build())
}, lowbwt = lowbwt, sids = sids)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-53cccf2"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) {
    if (is.null(b) || nrow(b) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(is.na(differences), "", ifelse(differences == 0, "0", sprintf("%.1e", differences))),
             align = "r")
```

|                         |    full | reduced | poisson | overdispersed |
|:------------------------|--------:|--------:|--------:|--------------:|
| log marginal likelihood | 1.7e-07 | 1.5e-07 | 1.1e-08 |       1.0e-06 |
| fixed effects (sd)      | 5.0e-04 | 3.1e-04 | 4.9e-09 |       2.4e-05 |
| hyperparameters (sd)    |         |         |         |       4.3e-07 |

The differences are tiny. Refits with the official program plus single
fixes, and with the forked build before its latest fixes, show which
fixes explain them:

- the fixes of the variational Bayes correction of the means (van
  Niekerk and Rue 2024) account for those of the fixed effects, up to
  5e-4 posterior standard deviations in the logistic regressions: of its
  units ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)),
  and of its Newton steps’ matrix, which the official program forms
  before the iterations and never updates ([R-INLA bug
  137](https://github.com/ecorecipes/r-inla/tree/fix/137-vb-mean-correction-hessian-never-updated));
- the fix of the step of the likelihoods’ curvatures ([R-INLA bug
  136](https://github.com/ecorecipes/r-inla/tree/fix/136-likelihood-derivative-step-rounding-noise))
  accounts for the last digits of the marginal likelihoods, up to 2e-7;
- the fix of the skewness correction of the hyperparameters’ standard
  deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
  accounts for the rest of the marginal likelihood of the model with the
  observations’ effects, 1e-6.

## Summary

In this vignette we:

1.  Read the birth weights of 189 babies, and the sudden infant deaths
    in the counties of North Carolina in two periods.
2.  Fitted a logistic regression with a factor among its covariates,
    compared it with `glm`, and read its coefficients as odds ratios.
3.  Compared two logistic regressions by DIC, WAIC, the logarithmic
    score of their CPOs and their marginal likelihoods.
4.  Predicted probabilities on the scale of the response, from rows with
    missing responses.
5.  Fitted a Poisson regression with expected counts, found the counts
    overdispersed, and added an effect for each observation.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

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

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

</div>

<div id="ref-gelman2014understanding" class="csl-entry">

Gelman, Andrew, Jessica Hwang, and Aki Vehtari. 2014. “Understanding
Predictive Information Criteria for Bayesian Models.” *Statistics and
Computing* 24 (6): 997–1016.
<https://doi.org/10.1007/s11222-013-9416-2>.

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

<div id="ref-hosmer2013applied" class="csl-entry">

Hosmer, David W., Stanley Lemeshow, and Rodney X. Sturdivant. 2013.
*Applied Logistic Regression*. Wiley.
<https://doi.org/10.1002/9781118548387>.

</div>

<div id="ref-mccullagh1989generalized" class="csl-entry">

McCullagh, P., and J. A. Nelder. 1989. *Generalized Linear Models*.
Springer US. <https://doi.org/10.1007/978-1-4899-3242-6>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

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

<div id="ref-rue2017bayesian" class="csl-entry">

Rue, Håvard, Andrea Riebler, Sigrunn H. Sørbye, Janine B. Illian, Daniel
P. Simpson, and Finn K. Lindgren. 2017. “Bayesian Computing with INLA: A
Review.” *Annual Review of Statistics and Its Application* 4 (1):
395–421. <https://doi.org/10.1146/annurev-statistics-060116-054045>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
