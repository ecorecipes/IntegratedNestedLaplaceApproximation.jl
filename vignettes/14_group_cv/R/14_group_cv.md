# Leave-group-out cross-validation with R-INLA: interpolation or extrapolation?
Simon Frost

- [Two models](#two-models)
- [Leave-one-out and leave-group-out
  cross-validation](#leave-one-out-and-leave-group-out-cross-validation)

This is the R companion of the [Julia vignette](../14_group_cv.qmd),
which fits the same models with IntegratedNestedLaplaceApproximation.jl
and compares the results.

The example is the temporal one of Adin, Krainski, Lenzi, Liu,
Martínez-Minaya and Rue (2024), *Automatic cross-validation in
structured models: is it time to leave out leave-one-out?*, Spatial
Statistics 62, 100843
([doi:10.1016/j.spasta.2024.100843](https://doi.org/10.1016/j.spasta.2024.100843);
code in
[INLA_groupCV](https://github.com/spatialstatisticsupna/INLA_groupCV)).
Imperfect observations of shortwave radiation $x_t$ and surface
temperature $y_t$ are simulated at $t = 1, \dots, 2000$: $x$ is a
stationary AR(1) process with correlation 0.9 and unit variance, and
$y_t = 30 + x_t + \epsilon_t$ with $\epsilon_t \sim N(0, 0.05^2)$
(`data.R`, with the paper’s seed).

``` r
source("../../common.R")
temperature <- read.csv("../temperature.csv")
n <- nrow(temperature)
summary(temperature[, c("radiation_sq", "temperature")])
```

      radiation_sq      temperature   
     Min.   :-7.8517   Min.   :27.18  
     1st Qu.:-0.2353   1st Qu.:29.51  
     Median : 0.0174   Median :30.13  
     Mean   : 0.1740   Mean   :30.13  
     3rd Qu.: 0.5484   3rd Qu.:30.74  
     Max.   : 8.7905   Max.   :32.91  

## Two models

The first model explains temperature by a regression on the signed
square of radiation, $x_t |x_t|$, a deliberately imperfect covariate;
the second has no covariate but an AR(1) process in time,

$$\text{M1: } y_t = \beta_0 + \beta_1 x_t |x_t| + e_t, \qquad
\text{M2: } y_t = \beta_0 + u_t + e_t, \quad u \sim \text{AR(1)},$$

with R-INLA’s default priors. As in the paper’s code, the observation
precision of M2 is fixed at $\exp(\log(1 / 0.05)) = 20$ (the precision
of the simulated noise is $1/0.05^2 = 400$).

``` r
forms <- list(linear = temperature ~ 1 + radiation_sq, ar1 = temperature ~ 1 + f(time, model = "ar1"))
families <- list(linear = list(),
                 ar1 = list(hyper = list(prec = list(initial = log(1 / 0.05), fixed = TRUE))))
fit_model <- function(model, gcpo) {
    inla(forms[[model]], data = temperature, control.family = families[[model]],
         control.predictor = list(compute = TRUE),
         control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE, control.gcpo = c(list(enable = TRUE), gcpo)),
         control.inla = list(cmin = 0))
}
```

## Leave-one-out and leave-group-out cross-validation

R-INLA’s `control.gcpo` computes the predictive density of each
observation $y_i$ given the data without a group $I_i \ni i$ of
observations, $\pi(y_i \mid y_{-I_i})$, integrating over the
hyperparameters. (The paper calls `inla.group.cv()` after each fit
instead, which reruns the model with the hyperparameters fixed at their
posterior mode.) With `num.level.sets = -1` the groups are single
observations, which is leave-one-out cross-validation (LOOCV). The
values approximate the CPO values, which R-INLA computes another way:
closely for the linear model, to within 8% for the AR(1) model:

``` r
loo <- lapply(c(linear = "linear", ar1 = "ar1"), fit_model, gcpo = list(num.level.sets = -1))
sapply(loo, function(f) max(abs(f$gcpo$gcpo / f$cpo$cpo - 1)))
```

          linear          ar1 
    1.546543e-05 7.795711e-02 

``` r
loo$ar1$summary.hyperpar
```

                            mean          sd 0.025quant  0.5quant 0.975quant
    Precision for time 1.2865570 0.134084872  1.0354026 1.2821421  1.5624988
    Rho for time       0.9129723 0.009406556  0.8936494 0.9132712  0.9306208
                            mode
    Precision for time 1.2787089
    Rho for time       0.9134751

LOOCV asks how well a model interpolates: the AR(1) model predicts $y_t$
from $y_{t-1}$ and $y_{t+1}$ almost perfectly. To ask instead how well a
model predicts without the observations that are informative about
$y_i$, leave-group-out cross-validation (LGOCV) builds each group
automatically from the correlations of the linear predictors, here
adding up to `num.level.sets = 3` level sets of the absolute correlation
with $\eta_i$. The correlations come from the prior
(`strategy = "prior"`) or the posterior (`"posterior"`) of the AR(1)
model, and the same groups are then used for the linear model, so that
both models answer the same question.

``` r
groups_of <- function(f) lapply(f$gcpo$groups, function(g) g$idx)
lgo <- list()
for (strategy in c("prior", "posterior")) {
    ar1 <- fit_model("ar1", list(num.level.sets = 3, strategy = strategy))
    lgo[[strategy]] <- list(ar1 = ar1, linear = fit_model("linear", list(groups = groups_of(ar1))))
}
sapply(lgo, function(s) table(lengths(groups_of(s$ar1))))
```

      prior posterior
    3     2         4
    4     2         2
    5  1996      1994

``` r
lgo$prior$ar1$gcpo$groups[[1000]]
```

    $idx
    [1]  998  999 1000 1001 1002

    $corr
    [1] 0.8322689 0.9122877 1.0000000 0.9122877 0.8322689

The scores are the logarithmic score
$-\frac1n \sum_i \log \pi(y_i \mid y_{-I_i})$ and the mean squared
prediction error of the predictive means:

``` r
scores <- function(f) c(LS = -mean(log(f$gcpo$gcpo)), MSPE = mean((f$gcpo$mean - temperature$temperature)^2))
criteria <- function(model) {
    f <- loo[[model]]
    c(DIC = f$dic$dic, WAIC = f$waic$waic, LOOCV = scores(f),
      "LGOCV prior" = scores(lgo$prior[[model]]), "LGOCV posterior" = scores(lgo$posterior[[model]]))
}
round(rbind(linear = criteria("linear"), ar1 = criteria("ar1")), 3)
```

                DIC     WAIC LOOCV.LS LOOCV.MSPE LGOCV prior.LS LGOCV prior.MSPE
    linear 1503.026 1507.714    0.377      0.125          0.384            0.126
    ar1     847.158  622.083    0.349      0.116          0.825            0.303
           LGOCV posterior.LS LGOCV posterior.MSPE
    linear              0.384                0.126
    ar1                 0.824                0.302

DIC, WAIC and LOOCV all prefer the AR(1) model, which interpolates the
series; with the groups removed, the linear model predicts better.

``` r
plot(temperature$radiation_sq, temperature$temperature, pch = 20, col = "grey", ylim = c(25, 35),
     xlab = "signed square of radiation", ylab = "temperature")
o <- order(temperature$radiation_sq)
lines(temperature$radiation_sq[o], loo$linear$summary.fitted.values$`0.5quant`[o], col = "blue", lwd = 2)
points(temperature$radiation_sq, loo$ar1$summary.fitted.values$`0.5quant`, col = "red", pch = ".")
legend("topleft", c("linear", "AR(1)"), col = c("blue", "red"), lty = c(1, NA), pch = c(NA, 20), bty = "n")
```

<div id="fig-fit">

![](14_group_cv_files/figure-commonmark/fig-fit-1.png)

Figure 1: Temperature against the signed square of radiation, with the
posterior medians of the fitted values of the linear (blue) and AR(1)
(red) models.

</div>
