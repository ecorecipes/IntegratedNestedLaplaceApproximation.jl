# Missing responses and covariates with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Missing responses](#missing-responses)
- [Missing covariates](#missing-covariates)
  - [Ignoring the missing values](#ignoring-the-missing-values)
  - [Plugging in the imputation model’s
    predictions](#plugging-in-the-imputation-models-predictions)
  - [Imputation inside the model](#imputation-inside-the-model)
  - [Multiple imputation](#multiple-imputation)
- [INLA within Metropolis–Hastings](#inla-within-metropolishastings)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Data sets often have missing values, and how they went missing decides
how they can be handled (Little and Rubin 2019). They are **missing
completely at random** (MCAR) if the missingness depends on nothing in
the data, observed or not; **missing at random** (MAR) if it depends
only on observed values; and **missing not at random** (MNAR) if it
depends on the missing values themselves. Under MCAR and MAR the
missingness mechanism can be ignored in a likelihood-based or Bayesian
analysis, provided the model uses the observed values that it depends
on; under MNAR it has to be modelled.

Where the values are missing matters too. A missing **response** is just
another unknown of the model: its posterior predictive distribution
follows from the fit. A missing **covariate** is different: the model
says nothing about how covariates arise, and R-INLA, which treats
covariates as known, drops the term of a missing covariate from that
observation’s linear predictor, as if the covariate were zero. The
covariate needs a model of its own, an **imputation model**, either
fitted inside the main model, or used to draw values of the covariate
over which fits of the main model are averaged.

The vignette follows Gómez-Rubio (2020, ch. 12) and Gómez-Rubio et al.
(2019), on two data sets of the R package mice (van Buuren and
Groothuis-Oudshoorn 2011): the heights and weights of Dutch children
(Schönbeck et al. 2011), and the body mass index and cholesterol of 25
adults (Schafer 1997). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al.
2017, 2026; van Niekerk et al. 2023), and INLA within
Metropolis–Hastings with INLABMA (Gómez-Rubio and Rue 2018; Gómez-Rubio
and Bivand 2023), in R (R Core Team 2026), with figures drawn by ggplot2
(Wickham 2016). The [Julia vignette](../25_missing_data.qmd) fits the
same models with IntegratedNestedLaplaceApproximation.jl (Frost 2026) in
Julia (Bezanson et al. 2017).

## Setup

``` r
library(INLA)
library(INLABMA)
library(ggplot2)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. A tuning
step at start-up is timed even so; rarely, it changes the last digits of
a fit with many likelihood terms. TAUCS also avoids the expired
evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The Fifth Dutch Growth Study measured 10,030 children in 2009 (Schönbeck
et al. 2011). Their heights and weights, distributed with mice as
`fdgs`, have a few missing values. As in Gómez-Rubio (2020, sec. 12.3),
the analysis uses the children with a missing height or weight and a
random sample of 1,000 of the others. mice is distributed under the GNU
General Public License, so its data are not part of this repository:
this vignette writes the sample to a CSV file, which the Julia vignette
reads (render this vignette first), and fits the data as written, so
that both vignettes fit the same numbers. Sex becomes an indicator,
`girl`:

``` r
data(fdgs, package = "mice")
incomplete <- which(is.na(fdgs$hgt) | is.na(fdgs$wgt))
set.seed(1)
complete <- sample(setdiff(seq_len(nrow(fdgs)), incomplete), 1000)
children <- fdgs[c(incomplete, complete), ]
write.csv(data.frame(id = children$id, age = children$age, girl = as.numeric(children$sex == "girl"),
                     hgt = children$hgt, wgt = children$wgt), "../fdgs.csv", row.names = FALSE)
fdgs <- read.csv("../fdgs.csv")
head(fdgs)
```

          id       age girl   hgt    wgt
    1 100981  7.488022    0    NA 23.200
    2 100984  5.760438    1 116.6     NA
    3 103811  6.412047    0 115.7     NA
    4 104048 15.052704    1 167.3     NA
    5 105706  1.013005    0    NA  8.445
    6 105872  2.067077    0  85.0     NA

``` r
c(children = nrow(fdgs), missing_height = sum(is.na(fdgs$hgt)), missing_weight = sum(is.na(fdgs$wgt)))
```

          children missing_height missing_weight 
              1043             23             20 

Age is in years, height in cm and weight in kg. Whether a value is
missing is unlikely to depend on the value itself, so MAR is a
reasonable assumption.

## Missing responses

A linear model of height on age and sex, with R-INLA’s default priors,
treats the missing heights as unknowns. With
`control.predictor = list(compute = TRUE)` R-INLA computes the marginals
of the linear predictor of every row, the missing ones included:

``` r
M_hgt <- inla(hgt ~ age + girl, data = fdgs, control.predictor = list(compute = TRUE))
M_hgt$summary.fixed[, 1:5]
```

                     mean         sd 0.025quant  0.5quant 0.975quant
    (Intercept) 77.148119 0.72035901  75.735274 77.148120  78.560958
    age          6.022575 0.05543529   5.913849  6.022575   6.131300
    girl        -4.716074 0.73041649  -6.148635 -4.716076  -3.283499

For a row with a missing height, the linear predictor is the child’s
expected height, whose posterior is its fitted value. The posterior
predictive distribution of the height itself adds the residual variance,
whose posterior mean follows from the precision’s marginal:

``` r
missing_height <- which(is.na(fdgs$hgt))
expected <- M_hgt$summary.fitted.values[missing_height, c("mean", "sd")]
residual_variance <- inla.emarginal(function(tau) 1 / tau, M_hgt$marginals.hyperpar[[1]])
head(data.frame(fdgs[missing_height, c("age", "girl")], expected,
                predictive_sd = sqrt(expected$sd^2 + residual_variance)), 4)
```

            age girl      mean        sd predictive_sd
    1 7.4880219    0 122.24529 0.5356605      11.65044
    5 1.0130048    0  83.24902 0.6834749      11.65817
    7 0.3668720    1  74.64156 0.6788197      11.65790
    8 0.9390828    0  82.80382 0.6860628      11.65832

The expected heights have posterior standard deviations under a
centimetre, but the heights themselves predictive standard deviations of
about 12 cm: a model of age and sex leaves most of the children’s
variation unexplained.

## Missing covariates

Weight explains height better, but 20 children have no weight. A model
of weight on age and sex, fitted the same way, is the imputation model:

``` r
M_wgt <- inla(wgt ~ age + girl, data = fdgs, control.predictor = list(compute = TRUE),
              control.compute = list(config = TRUE))
M_wgt$summary.fixed[, 1:5]
```

                     mean         sd 0.025quant  0.5quant 0.975quant
    (Intercept)  6.259187 0.43605633   5.403948  6.259187   7.114425
    age          3.330942 0.03369619   3.264853  3.330942   3.397030
    girl        -2.378944 0.44617125  -3.254019 -2.378944  -1.503866

``` r
missing_weight <- which(is.na(fdgs$wgt))
```

### Ignoring the missing values

R-INLA drops the term of a missing covariate from the observation’s
linear predictor, so fitting height on age, sex and weight as it is
treats the missing weights as zero, and lets 20 children of real weight
pull the coefficients. Dropping those children instead, the complete
cases, is valid under MCAR and here costs little:

``` r
M_zero <- inla(hgt ~ age + girl + wgt, data = fdgs)
M_complete <- inla(hgt ~ age + girl + wgt, data = fdgs[-missing_weight, ])
```

### Plugging in the imputation model’s predictions

The simplest imputation plugs the posterior means of the missing
weights’ expected values into the data (Gómez-Rubio 2020, sec. 12.4). It
ignores their uncertainty, and the scatter of the children’s weights
around their expected values:

``` r
plugged <- fdgs
plugged$wgt[missing_weight] <- M_wgt$summary.fitted.values[missing_weight, "mean"]
M_plugin <- inla(hgt ~ age + girl + wgt, data = plugged)
```

### Imputation inside the model

The imputation model can be part of the model of height (Gómez-Rubio et
al. 2019), as in the joint models of measurement error (Muff et al.
2015). The children’s true weights $x_i$ are a latent effect with a
nearly flat prior (an `iid` effect whose precision is fixed at
$e^{-15}$). Three likelihoods tie them to the data: the heights, whose
linear predictor holds a copy of $x_i$ scaled by the coefficient of
weight $\beta_w$, with a $N(0, 100)$ prior; the imputation model, a
Gaussian likelihood of zeros,
$0 = \alpha_0 + \alpha_a \text{age}_i + \alpha_g \text{girl}_i - x_i + e_i$;
and the observed weights, $\text{wgt}_i = x_i$, through a Gaussian
likelihood whose precision is fixed at $e^{10}$. The missing weights are
missing responses of the third likelihood, and so are estimated from the
imputation model and from the heights:

``` r
n <- nrow(fdgs)
zs <- rep(0, n)
one <- rep(1, n)
nas <- rep(NA, n)
Y <- matrix(NA, 3 * n, 3)
Y[1:n, 1] <- fdgs$hgt
Y[n + 1:n, 2] <- 0
Y[2 * n + 1:n, 3] <- fdgs$wgt
joint <- list(Y = Y, beta0 = c(one, zs, zs), beta_age = c(fdgs$age, zs, zs), beta_girl = c(fdgs$girl, zs, zs),
              alpha0 = c(zs, one, zs), alpha_age = c(zs, fdgs$age, zs), alpha_girl = c(zs, fdgs$girl, zs),
              x_outcome = c(1:n, nas, nas), x = c(nas, 1:n, 1:n), x_weight = c(zs, -one, one))
flat <- list(prec = list(initial = -15, fixed = TRUE))
beta_100 <- list(beta = list(param = c(0, 0.01), fixed = FALSE))
exact <- list(prec = list(initial = 10, fixed = TRUE))
M_joint <- inla(Y ~ 0 + beta0 + beta_age + beta_girl + alpha0 + alpha_age + alpha_girl +
                    f(x, x_weight, model = "iid", values = 1:n, hyper = flat) +
                    f(x_outcome, copy = "x", hyper = beta_100),
                data = joint, family = c("gaussian", "gaussian", "gaussian"),
                control.family = list(list(), list(), list(hyper = exact)))
M_joint$summary.hyperpar[, 1:5]
```

                                                      mean           sd  0.025quant
    Precision for the Gaussian observations    0.008171695 0.0003622402 0.007472823
    Precision for the Gaussian observations[2] 0.019753325 0.0008704822 0.018078838
    Beta for x_outcome                         0.499082923 0.0487517518 0.400531953
                                                  0.5quant  0.975quant
    Precision for the Gaussian observations    0.008166727 0.008898725
    Precision for the Gaussian observations[2] 0.019739722 0.021505420
    Beta for x_outcome                         0.499954979 0.592437005

The imputed weights are the posteriors of the missing children’s $x_i$:

``` r
head(M_joint$summary.random$x[missing_weight, c("ID", "mean", "sd")], 4)
```

      ID     mean       sd
    2  2 24.87038 6.782098
    3  3 27.62364 6.780409
    4  4 54.82297 6.782909
    6  6 12.30246 6.783811

### Multiple imputation

Instead, the weights can be drawn from the imputation model, the model
of height fitted to each completed data set, and the fits averaged
(Gómez-Rubio 2020, sec. 12.4.1). Each draw takes the missing weights’
expected values and a precision from the joint posterior of the weight
model, and adds the children’s scatter around them; Gómez-Rubio (2020)
draws the expected values alone. With 50 draws, the fits are merged with
equal weights by `inla.merge()`, whose marginals are the mixtures of the
fits’ marginals (it warns that it is experimental):

``` r
set.seed(1)
draws <- inla.posterior.sample(50, M_wgt, seed = 1)
imputed <- sapply(draws, function(s) {
    s$latent[missing_weight, 1] + rnorm(length(missing_weight), 0, 1 / sqrt(s$hyperpar[[1]]))
})
imputation_fits <- lapply(seq_len(ncol(imputed)), function(k) {
    completed <- fdgs
    completed$wgt[missing_weight] <- imputed[, k]
    inla(hgt ~ age + girl + wgt, data = completed)
})
M_mi <- suppressWarnings(inla.merge(imputation_fits, rep(1, length(imputation_fits))))
```

The coefficient of weight under each approach:

``` r
coefficient <- function(table, name) unlist(table[name, c("mean", "sd")])
rbind(`missing as zero` = coefficient(M_zero$summary.fixed, "wgt"),
      `complete cases` = coefficient(M_complete$summary.fixed, "wgt"),
      `plug-in` = coefficient(M_plugin$summary.fixed, "wgt"),
      `imputation inside the model` = coefficient(M_joint$summary.hyperpar, "Beta for x_outcome"),
      `multiple imputation` = coefficient(M_mi$summary.fixed, "wgt"))
```

                                     mean         sd
    missing as zero             0.3178538 0.04143627
    complete cases              0.5027921 0.04897427
    plug-in                     0.5027961 0.04881064
    imputation inside the model 0.4990829 0.04875175
    multiple imputation         0.4921275 0.04875088

Treating the missing weights as zero biases the coefficient down, by
more than a third. The other approaches agree, as they should with 20
missing values among 1,043 and weights that are MAR: the imputed weights
add little information, and their uncertainty widens the posterior
little.

## INLA within Metropolis–Hastings

A small data set shows the uncertainty of imputation better. `nhanes2`
holds the age group, body mass index (BMI, kg/m²) and cholesterol
(mg/dl) of 25 adults of the US National Health and Nutrition Examination
Survey (Schafer 1997), 9 of them without a BMI and 10 without a
cholesterol level. The vignette writes it, with indicators of the two
older age groups:

``` r
data(nhanes2, package = "mice")
write.csv(data.frame(age40_59 = as.numeric(nhanes2$age == "40-59"), age60_99 = as.numeric(nhanes2$age == "60-99"),
                     bmi = nhanes2$bmi, chl = nhanes2$chl), "../nhanes2.csv", row.names = FALSE)
nhanes <- read.csv("../nhanes2.csv")
summary(nhanes)
```

        age40_59       age60_99         bmi             chl       
     Min.   :0.00   Min.   :0.00   Min.   :20.40   Min.   :113.0  
     1st Qu.:0.00   1st Qu.:0.00   1st Qu.:22.65   1st Qu.:185.0  
     Median :0.00   Median :0.00   Median :26.75   Median :187.0  
     Mean   :0.28   Mean   :0.24   Mean   :26.56   Mean   :191.4  
     3rd Qu.:1.00   3rd Qu.:0.00   3rd Qu.:28.93   3rd Qu.:212.0  
     Max.   :1.00   Max.   :1.00   Max.   :35.30   Max.   :284.0  
                                   NAs    :9       NAs    :10     

Cholesterol depends on BMI and age group. The complete cases, the 16
adults with a BMI, give a first fit, with the missing cholesterol levels
as missing responses:

``` r
M_nhanes <- inla(chl ~ 1 + bmi + age40_59 + age60_99, data = nhanes[!is.na(nhanes$bmi), ])
M_nhanes$summary.fixed[, 1:5]
```

                     mean        sd  0.025quant  0.5quant 0.975quant
    (Intercept) 23.270937 61.725053 -91.2579079 20.356343  154.88909
    bmi          5.580666  2.178513   0.9982008  5.658551    9.70479
    age40_59    31.484836 17.798750  -6.5508800 32.495093   63.79195
    age60_99    57.324007 23.623607   6.5959864 58.883995   99.39839

Gómez-Rubio and Rue (2018) treat the missing BMIs $b$ as parameters, and
sample them by Metropolis–Hastings, with a fit of the model conditional
on them at each step: a proposal $b'$ is accepted with probability
$\min\{1, \pi(y \mid b') \pi(b') q(b \mid b') / (\pi(y \mid b) \pi(b) q(b' \mid b))\}$,
where $\pi(y \mid b)$ is the conditional fit’s marginal likelihood. The
prior of each missing BMI is normal, with the observed BMIs’ mean and
twice their standard deviation, and the proposal a normal random walk of
variance 10 (Gómez-Rubio 2020, sec. 12.5). INLABMA’s `INLAMH()` runs the
chain from the observed mean, with a function that returns the
conditional fit and its log marginal likelihood:

``` r
missing_bmi <- which(is.na(nhanes$bmi))
fit_bmi <- function(data, b) {
    data$bmi[missing_bmi] <- b
    fit <- inla(chl ~ 1 + bmi + age40_59 + age60_99, data = data)
    list(mlik = fit$mlik[1, 1], model = fit)
}
proposal_density <- function(b, b_new, log = TRUE) sum(dnorm(b_new, b, sqrt(10), log = TRUE))
proposal_draw <- function(b) rnorm(length(b), b, sqrt(10))
bmi_mean <- mean(nhanes$bmi, na.rm = TRUE)
bmi_sd <- sd(nhanes$bmi, na.rm = TRUE)
prior_bmi <- function(b, log = TRUE) sum(dnorm(b, bmi_mean, 2 * bmi_sd, log = TRUE))
set.seed(3)
chain <- INLAMH(nhanes, fit_bmi, rep(bmi_mean, length(missing_bmi)), proposal_draw, proposal_density, prior_bmi,
                n.sim = 100, n.burnin = 50, n.thin = 10, verbose = FALSE)
```

The chain keeps 100 draws, one in 10 of 1,000 steps after 50 of burn-in.
The draws of the missing BMIs:

``` r
bmi_draws <- do.call(rbind, chain$b.sim)
intervals <- data.frame(adult = factor(missing_bmi, levels = missing_bmi), median = apply(bmi_draws, 2, median),
                        lower = apply(bmi_draws, 2, quantile, 0.025), upper = apply(bmi_draws, 2, quantile, 0.975))
prior_interval <- qnorm(c(0.025, 0.975), bmi_mean, 2 * bmi_sd)
ggplot(intervals, aes(adult, median)) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = prior_interval[1], ymax = prior_interval[2], alpha = 0.15) +
    geom_pointrange(aes(ymin = lower, ymax = upper)) + labs(x = "adult", y = "BMI (kg/m²)") + theme_minimal()
```

<div id="fig-bmi">

![](25_missing_data_files/figure-commonmark/fig-bmi-1.svg)

Figure 1: Posterior medians and 95% intervals of the nine missing BMIs,
from 100 draws of INLA within Metropolis–Hastings, and the prior’s 95%
interval (shaded).

</div>

They are spread over most of the prior’s range: 16 adults tell little
about the missing BMIs. The posteriors of the coefficients merge the
fits of the draws:

``` r
M_mcmc <- suppressWarnings(inla.merge(lapply(chain$model.sim, function(m) m$model), rep(1, length(chain$model.sim))))
M_mcmc$summary.fixed[, c("mean", "sd")]
```

                    mean        sd
    (Intercept) 44.13874 58.187441
    bmi          4.85883  2.048826
    age40_59    29.38607 17.387911
    age60_99    52.91755 22.668212

The posteriors are close to the complete cases’: only two of the nine
adults without a BMI have a cholesterol level, so that the imputed BMIs
add little information about the coefficients.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the deterministic models with
the forked build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variable `INLA_FORK_LIB` (see the vignettes’ README),
and writes the summaries of both builds’ fits for the Julia vignette’s
comparison. The averages over random draws, the multiple imputation and
INLA within Metropolis–Hastings, are compared with the Julia vignette’s
statistically, through their summaries in another file:

``` r
source("../../rinla_builds.R")
official_fits <- list(height = M_hgt, weight = M_wgt, zero = M_zero, complete = M_complete, plugin = M_plugin,
                      joint = M_joint, nhanes = M_nhanes)
write_rinla_results(official_fits, "official")
## The averaged summaries, with the Monte Carlo standard errors of the means: from the spread of the
## conditional means over the independent imputations, and by batch means (10 batches) over the chain.
averaged <- function(fit, se) list(name = I(rownames(fit$summary.fixed)), mean = I(fit$summary.fixed$mean),
                                   sd = I(fit$summary.fixed$sd), mcse = I(se))
batch_se <- function(x) sd(colMeans(matrix(x, ncol = 10))) / sqrt(10)
mi_means <- sapply(imputation_fits, function(fit) fit$summary.fixed$mean)
mcmc_means <- sapply(chain$model.sim, function(m) m$model$summary.fixed$mean)
jsonlite::write_json(list(mi = averaged(M_mi, apply(mi_means, 1, sd) / sqrt(ncol(mi_means))),
                          mcmc = c(averaged(M_mcmc, apply(mcmc_means, 1, batch_se)),
                                   list(bmi_mean = I(colMeans(bmi_draws)), bmi_sd = I(apply(bmi_draws, 2, sd)),
                                        bmi_mcse = I(apply(bmi_draws, 2, batch_se))))),
                     "results_averaged.json", auto_unbox = TRUE, digits = I(17), pretty = TRUE)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(fdgs, joint, nhanes, missing_weight) {
    flat <- list(prec = list(initial = -15, fixed = TRUE))
    beta_100 <- list(beta = list(param = c(0, 0.01), fixed = FALSE))
    exact <- list(prec = list(initial = 10, fixed = TRUE))
    weight <- inla(wgt ~ age + girl, data = fdgs, control.predictor = list(compute = TRUE),
                   control.compute = list(config = TRUE))
    plugged <- fdgs
    plugged$wgt[missing_weight] <- weight$summary.fitted.values[missing_weight, "mean"]
    fits <- list(
        height = inla(hgt ~ age + girl, data = fdgs, control.predictor = list(compute = TRUE)),
        weight = weight,
        zero = inla(hgt ~ age + girl + wgt, data = fdgs),
        complete = inla(hgt ~ age + girl + wgt, data = fdgs[-missing_weight, ]),
        plugin = inla(hgt ~ age + girl + wgt, data = plugged),
        joint = inla(Y ~ 0 + beta0 + beta_age + beta_girl + alpha0 + alpha_age + alpha_girl +
                         f(x, x_weight, model = "iid", values = 1:nrow(fdgs), hyper = flat) +
                         f(x_outcome, copy = "x", hyper = beta_100),
                     data = joint, family = c("gaussian", "gaussian", "gaussian"),
                     control.family = list(list(), list(), list(hyper = exact))),
        nhanes = inla(chl ~ 1 + bmi + age40_59 + age60_99, data = nhanes[!is.na(nhanes$bmi), ]))
    list(fits = fits, build = rinla_build())
}, fdgs = fdgs, joint = joint, nhanes = nhanes, missing_weight = missing_weight)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and hyperparameters, in units of the
forked build’s posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|  | height | weight | zero | complete | plugin | joint | nhanes |
|:---|---:|---:|---:|---:|---:|---:|---:|
| log marginal likelihood | -1.0e-02 | 1.9e-03 | 2.9e-02 | -2.5e-02 | 2.0e-02 | -1.1e+00 | -4.4e-02 |
| fixed effects (sd) | 1.1e-03 | 2.1e-04 | 2.7e-04 | 5.9e-04 | 5.8e-04 | 3.5e-02 | 1.9e-02 |
| hyperparameters (sd) | 7.6e-03 | 1.9e-04 | 6.9e-03 | 7.2e-03 | 1.3e-03 | 2.7e-02 | 2.8e-03 |

The fits differ by up to 3.5e-2 posterior standard deviations, and their
log marginal likelihoods by up to 0.04, but the joint model’s by 1.1,
through two fixes. The skewness correction of the hyperparameters’
standard deviations starts the second of its two evaluations from the
latent field of the first ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)):
a refit with the official program plus that fix alone moves the fits by
up to 2e-2 posterior standard deviations. And with all-Gaussian data, as
in each of these models, R-INLA takes the log posterior of the
hyperparameters from an expansion of the likelihood whose terms cancel
and lose their digits, the more so for the joint model’s observations of
fixed precision $e^{10}$ ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)):
its fix moves the fits the rest of the way, by up to 4e-2 posterior
standard deviations, and the joint model’s log marginal likelihood by
1.1.

## Summary

In this vignette we:

1.  Wrote a sample of the Dutch growth study and the NHANES subset from
    mice, at render time.
2.  Computed the posteriors of missing responses, and their predictive
    distributions.
3.  Saw that R-INLA treats a missing covariate as zero, and compared the
    complete cases, a plug-in imputation, imputation inside the model
    with a copied latent effect, and multiple imputation merged with
    `inla.merge()`.
4.  Sampled missing covariates by INLA within Metropolis–Hastings with
    INLABMA’s `INLAMH()`, and merged the conditional fits.
5.  Refitted the deterministic models with R-INLA’s forked build, and
    named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-vanbuuren2011mice" class="csl-entry">

Buuren, Stef van, and Karin Groothuis-Oudshoorn. 2011.
“<span class="nocase">mice</span>: Multivariate Imputation by Chained
Equations in R.” *Journal of Statistical Software* 45 (3): 1–67.
<https://doi.org/10.18637/jss.v045.i03>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-gomezrubio2023inlabma" class="csl-entry">

Gómez-Rubio, Virgilio, and Roger Bivand. 2023. *INLABMA: Bayesian Model
Averaging with INLA*. <https://CRAN.R-project.org/package=INLABMA>.

</div>

<div id="ref-gomezrubio2019missing" class="csl-entry">

Gómez-Rubio, Virgilio, Michela Cameletti, and Marta Blangiardo. 2019.
*Missing Data Analysis and Imputation via Latent Gaussian Markov Random
Fields*. arXiv preprint arXiv:1912.10981.
<https://doi.org/10.48550/arXiv.1912.10981>.

</div>

<div id="ref-gomezrubio2018markov" class="csl-entry">

Gómez-Rubio, Virgilio, and Håvard Rue. 2018. “Markov Chain Monte Carlo
with the Integrated Nested Laplace Approximation.” *Statistics and
Computing* 28 (5): 1033–51. <https://doi.org/10.1007/s11222-017-9778-y>.

</div>

<div id="ref-little2019statistical" class="csl-entry">

Little, Roderick, and Donald Rubin. 2019. *Statistical Analysis with
Missing Data, Third Edition*. Wiley.
<https://doi.org/10.1002/9781119482260>.

</div>

<div id="ref-muff2015bayesian" class="csl-entry">

Muff, Stefanie, Andrea Riebler, Leonhard Held, Håvard Rue, and Philippe
Saner. 2015. “Bayesian Analysis of Measurement Error Models Using
Integrated Nested Laplace Approximations.” *Journal of the Royal
Statistical Society Series C: Applied Statistics* 64 (2): 231–52.
<https://doi.org/10.1111/rssc.12069>.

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

<div id="ref-schafer1997analysis" class="csl-entry">

Schafer, J. L. 1997. *Analysis of Incomplete Multivariate Data*. Chapman
& Hall/CRC. <https://doi.org/10.1201/9781439821862>.

</div>

<div id="ref-schonbeck2011increase" class="csl-entry">

Schönbeck, Yvonne, Henk Talma, Paula van Dommelen, et al. 2011.
“Increase in Prevalence of Overweight in Dutch Children and Adolescents:
A Comparison of Nationwide Growth Studies in 1980, 1997 and 2009.” *PLoS
ONE* 6 (11): e27608. <https://doi.org/10.1371/journal.pone.0027608>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
