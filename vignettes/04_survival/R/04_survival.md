# Survival models with R-INLA: recurrent kidney infections
Simon Frost

- [A Weibull model](#a-weibull-model)
- [A Cox proportional hazards model](#a-cox-proportional-hazards-model)

This is the R companion of the [Julia vignette](../04_survival.qmd),
which fits the same models with IntegratedNestedLaplaceApproximation.jl
and compares the results.

McGilchrist and Aisbett’s data record the times (in days) to the first
and second recurrence of kidney infection in 38 patients on portable
dialysis (`ID`). `event` is 1 for a recurrence and 0 when the time is
censored. The covariates are `age`, `sex` (1 for female) and indicators
`dis1`, `dis2` and `dis3` of three of the four types of kidney disease.
A frailty, an independent random effect per patient, is shared by each
patient’s two times.

``` r
source("../../common.R")
kidney <- read.csv("../kidney.csv")
head(kidney)
```

      time event age sex disease dis1 dis2 dis3 ID
    1    8     1  28   0       1    1    0    0  1
    2   16     1  28   0       1    1    0    0  1
    3   23     1  48   1       2    0    1    0  2
    4   13     0  48   1       2    0    1    0  2
    5   22     1  32   0       1    1    0    0  3
    6   28     1  32   0       1    1    0    0  3

## A Weibull model

The hazard is Weibull, $h(t) = \alpha t^{\alpha - 1} \exp(\eta)$, with
linear predictor

$$\eta_{ij} = \beta_0 + \beta_1\,\text{age}_{ij} + \beta_2\,\text{sex}_i
+ \beta_3\,\text{dis1}_i + \beta_4\,\text{dis2}_i + \beta_5\,\text{dis3}_i + u_i,
\qquad u_i \sim N(0, \tau^{-1}),$$

and a PC prior for the frailty precision putting the probability that
its standard deviation exceeds 1 at 0.01.

``` r
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
formula <- inla.surv(time, event) ~ age + sex + dis1 + dis2 + dis3 + f(ID, model = "iid", hyper = pc)
fit_weibull <- inla(formula, family = "weibullsurv", data = kidney,
                    control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
summary(fit_weibull)
```

    Time used:
        Pre = 1.31, Running = 0.932, Post = 0.105, Total = 2.35 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -5.179 0.913     -7.004   -5.168     -3.416 -5.169   0
    age          0.003 0.012     -0.022    0.003      0.027  0.003   0
    sex         -1.686 0.391     -2.472   -1.680     -0.937 -1.681   0
    dis1         1.233 0.680     -0.132    1.242      2.544  1.241   0
    dis2         1.307 0.628      0.047    1.315      2.519  1.315   0
    dis3         1.769 0.648      0.480    1.775      3.028  1.774   0

    Random effects:
      Name    Model
        ID IID model

    Model hyperparameters:
                                     mean     sd 0.025quant 0.5quant 0.975quant
    alpha parameter for weibullsurv  1.05  0.145      0.797     1.03       1.37
    Precision for ID                25.02 79.499      0.385     7.49     159.57
                                     mode
    alpha parameter for weibullsurv 1.007
    Precision for ID                0.775

    Deviance Information Criterion (DIC) ...............: 669.13
    Deviance Information Criterion (DIC, saturated) ....: -336.97
    Effective number of parameters .....................: 9.38

    Watanabe-Akaike information criterion (WAIC) ...: 673.14
    Effective number of parameters .................: 11.12

    Marginal log-Likelihood:  -354.11 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## A Cox proportional hazards model

The baseline hazard is piecewise constant on 15 intervals, and its
logarithm is a first-order random walk; R-INLA fits the model as a
Poisson regression on data expanded to one row per patient and interval
at risk.

``` r
fit_cox <- inla(formula, family = "coxph", data = kidney,
                control.hazard = list(model = "rw1", n.intervals = 15),
                control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
fit_cox$summary.fixed
```

                        mean         sd  0.025quant     0.5quant  0.975quant
    (Intercept) -4.934127066 0.80015462 -6.46098555 -4.950837559 -3.30896411
    age          0.002628664 0.01222665 -0.02138518  0.002623697  0.02667052
    sex         -1.615903034 0.36526610 -2.33650969 -1.614851347 -0.90148018
    dis1         1.184816781 0.66304377 -0.15474636  1.196971942  2.45385023
    dis2         1.264430231 0.61285354  0.02688932  1.275160025  2.44000396
    dis3         1.697781462 0.62433426  0.43846072  1.708766868  2.89392935
                        mode          kld
    (Intercept) -4.949815215 9.063944e-08
    age          0.002623531 1.286638e-08
    sex         -1.614914751 1.000563e-08
    dis1         1.196540292 8.262244e-08
    dis2         1.274832229 7.984581e-08
    dis3         1.708542620 7.701504e-08

``` r
fit_cox$summary.hyperpar
```

                                        mean         sd 0.025quant    0.5quant
    Precision for ID                118.1778   648.7846    2.14136    20.49007
    Precision for baseline.hazard 22706.0851 24508.7818 1632.21377 15089.93093
                                  0.975quant        mode
    Precision for ID                803.1375    4.373898
    Precision for baseline.hazard 87790.1437 4506.586993

``` r
h <- fit_cox$summary.random$baseline.hazard
plot(h$ID, h$mean, type = "s", ylim = range(h$`0.025quant`, h$`0.975quant`), xlab = "days",
     ylab = "log baseline hazard")
lines(h$ID, h$`0.025quant`, type = "s", lty = 3)
lines(h$ID, h$`0.975quant`, type = "s", lty = 3)
```

<div id="fig-hazard">

![](04_survival_files/figure-commonmark/fig-hazard-1.png)

Figure 1: Baseline hazard of the Cox model: posterior mean of the log
hazard and its 95% interval, per interval.

</div>
