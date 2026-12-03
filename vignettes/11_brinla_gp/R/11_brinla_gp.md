# Gaussian process regression with R-INLA: fossils, interpolation and survival
Simon Frost

- [Strontium in fossil shells](#strontium-in-fossil-shells)
- [Penalised-complexity priors](#penalised-complexity-priors)
- [Interpolation with uncertainty](#interpolation-with-uncertainty)
- [A Gaussian process in a survival
  model](#a-gaussian-process-in-a-survival-model)

This is the R companion of the [Julia vignette](../11_brinla_gp.qmd),
which fits the same models with IntegratedNestedLaplaceApproximation.jl
and compares the results.

The examples follow the Gaussian process regression chapter of Faraway,
Wang and Yue (2018), *Bayesian Regression Modeling with INLA*, and its
script [`gpr.R`](https://julianfaraway.github.io/brinla/scripts/gpr.R).
A Gaussian process with a Matérn covariance is represented, by the
stochastic partial differential equation (SPDE) approach, by a Gaussian
Markov random field of weights on the basis functions of a mesh, here
quadratic B-splines on an interval. An observation matrix $A$ maps the
weights to the process at the data locations, and `inla.stack` collects
the data, the matrices and the effects. The book’s mesh functions have
moved from INLA to fmesher: `inla.mesh.1d` is now `fm_mesh_1d`, and
`inla.spde.make.A` is `fm_basis`.

The fossil and larynx data come from the book’s R package, brinla, whose
licence does not allow them to be redistributed here: `../data.R`
downloads them from the book’s repository and makes the data frames used
here, which it also writes to the CSV files that the Julia vignette
reads (see the [README](../README.md)).

``` r
source("../../common.R")
library(fmesher)
source("../data.R", chdir = TRUE)    # the data frames fossil and larynx
```

## Strontium in fossil shells

The ratio `sr` of strontium isotopes in 106 fossil shells varies with
their age (millions of years). As in the book, the response is
$y = 100\,(\text{sr} - 0.7)$, modelled as a smooth function of age plus
noise:

$$y_i = f(\text{age}_i) + \epsilon_i, \qquad \epsilon_i \sim N(0, \sigma_\epsilon^2),$$

with $f$ a Matérn process of smoothness $\nu = \alpha - 1/2 = 3/2$
($\alpha = 2$ in one dimension). The mesh has 25 equally spaced knots
over the range of the ages, with quadratic B-splines:

``` r
mesh <- fm_mesh_1d(seq(min(fossil$age), max(fossil$age), length.out = 25), degree = 2)
mesh$m
```

    [1] 24

`inla.spde2.matern` parameterises the field by $\log\tau = \log\tau_0 +
\theta_1$ and $\log\kappa = \log\kappa_0 + \theta_2$. With $\theta = 0$,
$\tau_0$ and $\kappa_0$ give a range $\sqrt{8\nu}/\kappa$ of a quarter
of the span of the ages and a standard deviation, $\sigma^2 =
1/(4\kappa^3\tau^2)$ here, equal to that of $y$. The prior of $\theta$
is a vague normal (precision $10^{-4}$):

``` r
nu <- 2 - 1 / 2
sigma0 <- sd(fossil$y)
rho0 <- 0.25 * (max(fossil$age) - min(fossil$age))
kappa0 <- sqrt(8 * nu) / rho0
tau0 <- 1 / (4 * kappa0^3 * sigma0^2)^0.5
spde <- inla.spde2.matern(mesh, alpha = 2, B.tau = cbind(log(tau0), 1, 0), B.kappa = cbind(log(kappa0), 0, 1),
                          theta.prior.prec = 1e-4)
index <- inla.spde.make.index("field", n.spde = spde$n.spde)
stack <- inla.stack(data = list(y = fossil$y), A = list(fm_basis(mesh, fossil$age)), effects = list(index),
                    tag = "est")
fit_matern <- inla(y ~ -1 + f(field, model = spde), data = inla.stack.data(stack),
                   control.predictor = list(A = inla.stack.A(stack), compute = TRUE),
                   control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
fit_matern$summary.hyperpar
```

                                                  mean        sd  0.025quant
    Precision for the Gaussian observations 16.5962386 2.4868118 12.19956442
    Theta1 for field                         0.6036514 0.2831893  0.04667613
    Theta2 for field                        -1.3108757 0.3376899 -1.99502248
                                              0.5quant 0.975quant       mode
    Precision for the Gaussian observations 16.4267720 21.9671961 16.1171990
    Theta1 for field                         0.6034635  1.1617179  0.6026838
    Theta2 for field                        -1.3043256 -0.6658434 -1.2757602

`inla.spde.result` turns the posteriors of $\theta$ into those of the
range and the variance of the field:

``` r
field <- inla.spde.result(fit_matern, "field", spde)
range <- inla.tmarginal(exp, field$marginals.log.range.nominal[[1]])
stdev <- inla.tmarginal(function(x) exp(x / 2), field$marginals.log.variance.nominal[[1]])
rbind(range = unlist(inla.zmarginal(range, silent = TRUE)),
      stdev = unlist(inla.zmarginal(stdev, silent = TRUE)))
```

              mean        sd quant0.025 quant0.25  quant0.5 quant0.75 quant0.975
    range 30.63734 10.738383  15.243372 22.956789 28.689588 36.201568  56.958608
    stdev  3.29027  1.456872   1.391133  2.264878  2.969036  3.963033   7.006536

``` r
rows <- inla.stack.index(stack, "est")$data
fitted <- fit_matern$summary.fitted.values[rows, ]
o <- order(fossil$age)
plot(y ~ age, data = fossil, pch = 20, col = "grey40", xlab = "age (million years)", ylab = "100 (sr - 0.7)")
lines(fossil$age[o], fitted$mean[o])
lines(fossil$age[o], fitted$`0.025quant`[o], lty = 2)
lines(fossil$age[o], fitted$`0.975quant`[o], lty = 2)
```

<div id="fig-fossil">

![](11_brinla_gp_files/figure-commonmark/fig-fossil-1.png)

Figure 1: Strontium ratios against age, with the posterior mean of the
fitted curve and its 95% interval.

</div>

## Penalised-complexity priors

`inla.spde2.pcmatern` parameterises the field by its range and standard
deviation instead, with penalised-complexity priors: here
$P(\text{range} < 5) = 0.05$ and $P(\sigma > 2) = 0.05$.

``` r
spde_pc <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(5, 0.05), prior.sigma = c(2, 0.05))
fit_pc <- inla(y ~ -1 + f(field, model = spde_pc), data = inla.stack.data(stack),
               control.predictor = list(A = inla.stack.A(stack), compute = TRUE),
               control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
fit_pc$summary.hyperpar
```

                                                 mean        sd 0.025quant
    Precision for the Gaussian observations 16.590369 2.4874919  12.195120
    Range for field                         25.439444 6.3880367  15.559825
    Stdev for field                          2.355889 0.6279693   1.401114
                                             0.5quant 0.975quant      mode
    Precision for the Gaussian observations 16.419976  21.965420 16.107193
    Range for field                         24.550060  40.531732 22.710015
    Stdev for field                          2.263503   3.853184  2.074416

## Interpolation with uncertainty

Six points on $[0, 1]$ are interpolated by a Gaussian process on a finer
mesh (100 knots), with priors $P(\text{range} < 0.05) = 0.1$ and
$P(\sigma > 5) = 0.05$. The observations are treated as almost exact:
the log precision of the noise is fixed at 12 (a standard deviation of
about 0.0025). Much larger values make R-INLA’s results sensitive to
rounding, as the precision matrix of the field given the data becomes
badly conditioned. The predictions at 101 points of a grid come from a
second stack, whose responses are missing, joined to that of the data:

``` r
x <- c(0, 0.1, 0.2, 0.3, 0.7, 1)
y <- c(0, 0.5, 0, -0.5, 1, 0)
grid <- seq(0, 1, length.out = 101)
mesh_unit <- fm_mesh_1d(seq(0, 1, length.out = 100), degree = 2)
spde_unit <- inla.spde2.pcmatern(mesh_unit, alpha = 2, prior.range = c(0.05, 0.1), prior.sigma = c(5, 0.05))
index_unit <- inla.spde.make.index("field", n.spde = spde_unit$n.spde)
stack_est <- inla.stack(data = list(y = y), A = list(fm_basis(mesh_unit, x)), effects = list(index_unit),
                        tag = "est")
stack_pred <- inla.stack(data = list(y = NA), A = list(fm_basis(mesh_unit, grid)), effects = list(index_unit),
                         tag = "pred")
stack_all <- inla.stack(stack_est, stack_pred)
fit_interp <- inla(y ~ -1 + f(field, model = spde_unit), data = inla.stack.data(stack_all),
                   control.predictor = list(A = inla.stack.A(stack_all), compute = TRUE),
                   control.family = list(hyper = list(prec = list(initial = 12, fixed = TRUE))),
                   control.inla = list(cmin = 0))
fit_interp$summary.hyperpar
```

                         mean        sd 0.025quant  0.5quant 0.975quant       mode
    Range for field 0.1752805 0.1329165 0.02094841 0.1402608  0.5110259 0.06308181
    Stdev for field 0.5885811 0.1986789 0.28375272 0.5601350  1.0570771 0.50810678

``` r
pred <- fit_interp$summary.linear.predictor[inla.stack.index(stack_all, "pred")$data, ]
plot(x, y, pch = 19, ylim = c(-2, 2.5), xlab = "x", ylab = "y")
lines(grid, pred$mean)
lines(grid, pred$`0.025quant`, lty = 2)
lines(grid, pred$`0.975quant`, lty = 2)
```

<div id="fig-interpolation">

![](11_brinla_gp_files/figure-commonmark/fig-interpolation-1.png)

Figure 2: The six points, and the posterior mean of the interpolating
process with its 95% interval.

</div>

## A Gaussian process in a survival model

The survival times `time` of 90 men with cancer of the larynx (censored
when `delta` is 0) have a Weibull likelihood, with a log hazard that is
a smooth function of their age at diagnosis:

$$h(t) = \alpha t^{\alpha - 1} \exp(f(\text{age})),$$

with $f$ a Matérn process on a 25-knot mesh over the ages, and priors
$P(\text{range} < 20) = 0.1$ and $P(\sigma > 10) = 0.05$. The model has
no intercept: the field, which is not constrained, includes it.

``` r
mesh_age <- fm_mesh_1d(seq(min(larynx$age), max(larynx$age), length.out = 25), degree = 2)
spde_age <- inla.spde2.pcmatern(mesh_age, alpha = 2, prior.range = c(20, 0.1), prior.sigma = c(10, 0.05))
index_age <- inla.spde.make.index("field", n.spde = spde_age$n.spde)
stack_surv <- inla.stack(data = list(time = larynx$time, delta = larynx$delta),
                         A = list(fm_basis(mesh_age, larynx$age)), effects = list(index_age), tag = "est")
fit_surv <- inla(inla.surv(time, delta) ~ -1 + f(field, model = spde_age), family = "weibullsurv",
                 data = inla.stack.data(stack_surv),
                 control.predictor = list(A = inla.stack.A(stack_surv), compute = TRUE),
                 control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
fit_surv$summary.hyperpar
```

                                          mean           sd 0.025quant   0.5quant
    alpha parameter for weibullsurv   1.000318   0.02260331  0.9565939   1.000049
    Range for field                 195.377132 161.83915586 43.1488278 149.865384
    Stdev for field                   1.602728   0.92018291  0.4807175   1.391169
                                    0.975quant      mode
    alpha parameter for weibullsurv   1.045587  0.999486
    Range for field                 626.674025 94.065332
    Stdev for field                   3.970950  1.045184

``` r
eta <- fit_surv$summary.linear.predictor[inla.stack.index(stack_surv, "est")$data, ]
o <- order(larynx$age)
plot(larynx$age[o], eta$mean[o], type = "l", ylim = range(eta$`0.025quant`, eta$`0.975quant`),
     xlab = "age at diagnosis", ylab = "log hazard")
lines(larynx$age[o], eta$`0.025quant`[o], lty = 2)
lines(larynx$age[o], eta$`0.975quant`[o], lty = 2)
```

<div id="fig-survival">

![](11_brinla_gp_files/figure-commonmark/fig-survival-1.png)

Figure 3: Log hazard (up to the Weibull baseline) against age: posterior
mean and 95% interval.

</div>
