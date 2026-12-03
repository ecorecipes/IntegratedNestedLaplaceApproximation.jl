# Bayesian linear regression with R-INLA: air pollution and unemployment
Simon Frost

- [Multiple linear regression](#multiple-linear-regression)
- [Informative priors](#informative-priors)
- [Model checking](#model-checking)
- [Robust regression with Student-t
  errors](#robust-regression-with-student-t-errors)
- [Regression with autoregressive
  errors](#regression-with-autoregressive-errors)

This is the R companion of the [Julia
vignette](../09_brinla_regression.qmd), which fits the same models with
IntegratedNestedLaplaceApproximation.jl and compares the results.

The examples follow the linear regression chapter of Faraway, Wang and
Yue (2018), *Bayesian Regression Modeling with INLA*, and its script
[`blr.R`](https://julianfaraway.github.io/brinla/scripts/blr.R). Their
data come from the book’s R package, brinla, whose licence does not
allow them to be redistributed here: `../data.R` downloads them from the
book’s repository and makes the data frames used here, which it also
writes to the CSV files that the Julia vignette reads (see the
[README](../README.md)).

``` r
source("../../common.R")
source("../data.R", chdir = TRUE)    # the data frames usair and nz
head(usair)
```

               city SO2 negtemp manuf pop wind precip days
    1       Phoenix  10   -70.3   213 582  6.0   7.05   36
    2   Little Rock  13   -61.0    91 132  8.2  48.52  100
    3 San Francisco  12   -56.7   453 716  8.7  20.66   67
    4        Denver  17   -51.9   454 515  9.0  12.95   86
    5      Hartford  56   -49.1   412 158  9.0  43.37  127
    6    Wilmington  36   -54.0    80  80  9.0  40.25  114

## Multiple linear regression

The sulphur dioxide concentration `SO2` (μg/m³) of 41 US cities is
related to the negated mean annual temperature (`negtemp`, °F), the
number of manufacturers with at least 20 workers (`manuf`), the mean
wind speed (`wind`, mph), the annual precipitation (`precip`, inches)
and the number of days with precipitation (`days`). The population `pop`
is left out, as it is strongly correlated with `manuf`:

$$\text{SO2}_i \sim N(\mu_i, \sigma^2), \qquad
\mu_i = \beta_0 + \beta_1\,\text{negtemp}_i + \beta_2\,\text{manuf}_i + \beta_3\,\text{wind}_i
+ \beta_4\,\text{precip}_i + \beta_5\,\text{days}_i.$$

R-INLA’s default priors are a flat prior for the intercept, $N(0, 1000)$
priors (variance 1000) for the other coefficients and a log-gamma(1,
5e-5) prior for the precision $\tau = 1/\sigma^2$.

Three cities with the covariate values below and a missing response are
appended to the data: their fitted values are the predictions.
`control.predictor = list(compute = TRUE, link = 1)` computes the fitted
values, with the link of the (first) likelihood for rows without data.

``` r
new_cities <- data.frame(city = paste("new", 1:3), SO2 = NA, negtemp = c(-50, -60, -40),
                         manuf = c(150, 100, 400), pop = c(200, 100, 300), wind = c(6, 7, 8),
                         precip = c(10, 30, 20), days = c(20, 100, 40))
formula <- SO2 ~ negtemp + manuf + wind + precip + days
fit_gaussian <- inla(formula, data = rbind(usair, new_cities),
                     control.predictor = list(compute = TRUE, link = 1),
                     control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE),
                     control.inla = list(cmin = 0))
summary(fit_gaussian)
```

    Time used:
        Pre = 0.697, Running = 0.691, Post = 0.0998, Total = 1.49 
    Fixed effects:
                   mean     sd 0.025quant 0.5quant 0.975quant    mode kld
    (Intercept) 135.492 49.772     37.338  135.500    233.603 135.500   0
    negtemp       1.769  0.633      0.520    1.769      3.017   1.769   0
    manuf         0.026  0.005      0.017    0.026      0.035   0.026   0
    wind         -3.723  1.931     -7.529   -3.723      0.086  -3.723   0
    precip        0.625  0.387     -0.137    0.625      1.387   0.625   0
    days         -0.057  0.174     -0.399   -0.057      0.286  -0.057   0

    Model hyperparameters:
                                             mean    sd 0.025quant 0.5quant
    Precision for the Gaussian observations 0.004 0.001      0.003    0.004
                                            0.975quant  mode
    Precision for the Gaussian observations      0.006 0.004

    Deviance Information Criterion (DIC) ...............: 350.49
    Deviance Information Criterion (DIC, saturated) ....: 50.30
    Effective number of parameters .....................: 7.07

    Watanabe-Akaike information criterion (WAIC) ...: 352.75
    Effective number of parameters .................: 7.82

    Marginal log-Likelihood:  -208.74 
    CPO, PIT is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

With these vague priors the posterior means are close to the
least-squares estimates:

``` r
round(coef(summary(lm(formula, data = usair))), 4)
```

                Estimate Std. Error t value Pr(>|t|)
    (Intercept) 135.7714    50.0610  2.7121   0.0103
    negtemp       1.7714     0.6366  2.7824   0.0086
    manuf         0.0256     0.0046  5.5544   0.0000
    wind         -3.7379     1.9444 -1.9224   0.0627
    precip        0.6259     0.3885  1.6111   0.1161
    days         -0.0571     0.1748 -0.3265   0.7460

The posterior of the error standard deviation $\sigma = \tau^{-1/2}$,
from the marginal of the precision:

``` r
precision <- fit_gaussian$marginals.hyperpar$`Precision for the Gaussian observations`
sigma <- inla.tmarginal(function(tau) 1 / sqrt(tau), precision)
unlist(inla.zmarginal(sigma, silent = TRUE))
```

          mean         sd quant0.025  quant0.25   quant0.5  quant0.75 quant0.975 
     15.672558   1.861371  12.525586  14.346217  15.492598  16.799853  19.828857 

and the predictions for the three new cities, posteriors of their mean
SO2 concentrations:

``` r
fit_gaussian$summary.fitted.values[42:44, ]
```

                            mean        sd 0.025quant 0.5quant 0.975quant     mode
    fitted.Predictor.42 33.65542 14.785118   4.513238 33.65714   62.78765 33.66041
    fitted.Predictor.43 18.92792  5.275003   8.530902 18.92845   29.32190 18.92945
    fitted.Predictor.44 55.40645 17.463572  20.985784 55.40814   89.81737 55.41134

## Informative priors

`control.fixed` sets normal priors for the coefficients (here means 2
for `negtemp`, -3 for `wind` and 0 for the others, all with precision 1,
and mean 100 and precision 0.01 for the intercept), and `control.family`
the prior of the error precision, here a standard normal for $\log\tau$:

``` r
fit_priors <- inla(formula, data = usair,
                   control.fixed = list(mean.intercept = 100, prec.intercept = 0.01,
                                        mean = list(negtemp = 2, wind = -3, default = 0), prec = 1),
                   control.family = list(hyper = list(prec = list(prior = "gaussian", param = c(0, 1)))),
                   control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE),
                   control.inla = list(cmin = 0))
fit_priors$summary.fixed
```

                        mean          sd  0.025quant     0.5quant   0.975quant
    (Intercept) 102.39783666 9.561868658 83.64227331 102.39974382 121.14255005
    negtemp       1.38449033 0.212365896  0.96705030   1.38465918   1.80097335
    manuf         0.02547704 0.003999664  0.01760177   0.02547720   0.03335137
    wind         -2.95205061 0.802747372 -4.52664403  -2.95214796  -1.37690818
    precip        0.44087239 0.246238470 -0.04462319   0.44126355   0.92413186
    days          0.04051427 0.089782900 -0.13543011   0.04031843   0.21758033
                        mode          kld
    (Intercept) 102.39975578 5.543764e-11
    negtemp       1.38466029 3.419534e-09
    manuf         0.02547719 2.746996e-08
    wind         -2.95214970 2.709104e-10
    precip        0.44125678 1.896668e-08
    days          0.04032188 1.379009e-08

``` r
fit_priors$summary.hyperpar
```

                                                   mean          sd  0.025quant
    Precision for the Gaussian observations 0.005337342 0.001073055 0.003452825
                                              0.5quant  0.975quant        mode
    Precision for the Gaussian observations 0.00526436 0.007644739 0.005118202

The prior of the intercept (standard deviation 10) pulls it towards 100,
and the other coefficients adjust. The prior of $\log\tau$ is centred on
$\sigma = 1$, far below the residual standard deviation of about 15 that
the data indicate, but against 41 observations it only moves the
precision up a little.

## Model checking

The probability integral transform (PIT) values, the posterior
predictive probabilities $P(Y_i \le y_i \mid y_{-i})$ of each
observation given the others, should look like a sample from the uniform
distribution:

``` r
pit <- na.omit(fit_gaussian$cpo$pit)
par(mfrow = c(1, 2))
hist(pit, breaks = 10, main = NULL, xlab = "PIT")
plot(ppoints(length(pit)), sort(pit), xlab = "uniform quantiles", ylab = "sorted PIT values")
abline(0, 1)
```

<div id="fig-pit">

![](09_brinla_regression_files/figure-commonmark/fig-pit-1.png)

Figure 1: PIT values of the Gaussian model, and their quantiles against
those of the uniform distribution.

</div>

## Robust regression with Student-t errors

Replacing the normal errors by Student’s t (`family = "T"`) makes the
model robust to outlying cities. The likelihood has two hyperparameters,
the precision and the degrees of freedom $\nu$, whose default prior is a
PC prior with $P(\nu < 15) = 0.5$:

``` r
fit_t <- inla(formula, family = "T", data = usair,
              control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE),
              control.inla = list(cmin = 0))
fit_t$summary.fixed
```

                         mean           sd  0.025quant      0.5quant   0.975quant
    (Intercept) 119.662685938 43.176314407 35.21574769 119.462785084 205.28920338
    negtemp       1.447681749  0.544246779  0.39371081   1.441127581   2.53968784
    manuf         0.026540822  0.003583087  0.01933873   0.026582023   0.03351404
    wind         -4.039503324  1.642243132 -7.24930343  -4.048558528  -0.77799000
    precip        0.440975192  0.340859000 -0.22207392   0.438076184   1.12093151
    days         -0.006352823  0.155054398 -0.31249876  -0.006077017   0.29807756
                         mode          kld
    (Intercept) 119.478798368 2.739951e-08
    negtemp       1.441467756 4.372821e-08
    manuf         0.026581684 3.829588e-08
    wind         -4.048306481 3.049756e-08
    precip        0.438249172 3.497162e-08
    days         -0.006124919 2.487498e-08

``` r
fit_t$summary.hyperpar
```

                                                     mean         sd  0.025quant
    precision for the student-t observations  0.005265597 0.00150046 0.002889419
    degrees of freedom for student-t         10.118838729 7.08661937 3.614475313
                                                0.5quant   0.975quant        mode
    precision for the student-t observations 0.005074364  0.008745358 0.004719602
    degrees of freedom for student-t         8.101891716 28.982938712 5.670180632

The deviance information criterion (DIC), the widely applicable
information criterion (WAIC) and the log pseudo marginal likelihood
(LPML, the sum of the log CPO values) compare the two error models
(smaller DIC and WAIC, and larger LPML, are better):

``` r
criteria <- function(f) c(DIC = f$dic$dic, WAIC = f$waic$waic, LPML = sum(log(f$cpo$cpo), na.rm = TRUE))
rbind(normal = criteria(fit_gaussian), "Student t" = criteria(fit_t))
```

                   DIC     WAIC      LPML
    normal    350.4877 352.7532 -177.0283
    Student t 344.2473 344.6411 -172.7180

## Regression with autoregressive errors

`youth` and `adult` are the quarterly unemployment rates (%) of 15–19
year-olds and of adults in New Zealand from 1986 to 2011. Until 2008
young people had a lower minimum wage (`policy` “Different”, then
“Equal”). The youth rate is regressed on the centred adult rate
`centeredadult` and the policy, with an interaction. The residuals of a
least-squares fit are strongly autocorrelated:

``` r
acf(residuals(lm(youth ~ centeredadult * policy, data = nz)), main = "")
```

<div id="fig-acf">

![](09_brinla_regression_files/figure-commonmark/fig-acf-1.png)

Figure 2: Autocorrelation of the residuals of the least-squares fit.

</div>

so the errors are modelled by a stationary AR(1) process $u_t$, indexed
by the quarter `time`:

$$\text{youth}_t = \beta_0 + \beta_1\,\text{centeredadult}_t + \beta_2\,\text{Equal}_t
+ \beta_3\,\text{centeredadult}_t\,\text{Equal}_t + u_t, \qquad
u_t = \rho\,u_{t-1} + \epsilon_t.$$

R-INLA’s AR(1) model is parameterised by the marginal precision of $u_t$
and the lag-one correlation $\rho$. The precision of the Gaussian
likelihood is fixed at a large value, $e^8$ (`initial` is on the log
scale; a standard deviation of 0.018, below the resolution of the data),
which leaves the AR(1) process as the error term. The book fixes it at
$e^{15}$, but so large a value makes R-INLA’s results sensitive to
rounding: changing one covariate value in its last bit changes the
posterior standard deviation of $\rho$ by several percent.

``` r
fit_ar1 <- inla(youth ~ centeredadult * policy + f(time, model = "ar1"), data = nz,
                control.family = list(hyper = list(prec = list(initial = 8, fixed = TRUE))),
                control.inla = list(cmin = 0))
fit_ar1$summary.fixed
```

                                   mean        sd 0.025quant  0.5quant 0.975quant
    (Intercept)               16.337097 0.2882928  15.786786 16.330123  16.931905
    centeredadult              1.521163 0.1305124   1.259103  1.522308   1.776236
    policyEqual                9.025018 0.9290293   7.037521  9.069266  10.729565
    centeredadult:policyEqual  2.533656 0.5889171   1.350319  2.541857   3.668705
                                   mode          kld
    (Intercept)               16.331912 2.332321e-05
    centeredadult              1.522127 2.791504e-07
    policyEqual                9.201540 1.750771e-05
    centeredadult:policyEqual  2.541300 5.303707e-08

``` r
fit_ar1$summary.hyperpar
```

                            mean         sd 0.025quant  0.5quant 0.975quant
    Precision for time 0.4536483 0.08591041  0.3007660 0.4481260  0.6373032
    Rho for time       0.4979281 0.09215923  0.3106489 0.5006005  0.6710560
                            mode
    Precision for time 0.4412955
    Rho for time       0.4989089

``` r
beta <- fit_ar1$summary.fixed$mean
equal <- nz$policy == "Equal"
plot(nz$centeredadult, nz$youth, pch = ifelse(equal, 17, 1), xlab = "centred adult rate (%)",
     ylab = "youth rate (%)")
abline(beta[1], beta[2])
abline(beta[1] + beta[3], beta[2] + beta[4], lty = 2)
legend("topleft", c("different minimum wage", "equal minimum wage"), pch = c(1, 17), lty = 1:2)
```

<div id="fig-ar1">

![](09_brinla_regression_files/figure-commonmark/fig-ar1-1.png)

Figure 3: Youth against adult unemployment, with the posterior mean
regression lines under each policy.

</div>
