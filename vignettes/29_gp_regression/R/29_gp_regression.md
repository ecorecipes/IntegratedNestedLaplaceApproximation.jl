# Gaussian process regression in one dimension with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh and the basis](#the-mesh-and-the-basis)
  - [Two parameterisations](#two-parameterisations)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Range and standard deviation](#range-and-standard-deviation)
  - [The fitted curve](#the-fitted-curve)
- [Interpolation with uncertainty](#interpolation-with-uncertainty)
- [A Gaussian process in a survival
  model](#a-gaussian-process-in-a-survival-model)
- [A non-stationary Gaussian
  process](#a-non-stationary-gaussian-process)
  - [Local standard deviation and
    range](#local-standard-deviation-and-range)
  - [Credible bands for the local
    range](#credible-bands-for-the-local-range)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **Gaussian process** gives a smooth function a prior: the values of
$f$ at any points are jointly Gaussian, with a covariance that decreases
with the distance between them. With a Matérn covariance, the process is
the solution of a stochastic partial differential equation (SPDE), and
on a mesh of an interval it is represented by weights $w$ on basis
functions $\psi_k$, which form a Gaussian Markov random field (Lindgren
et al. 2011):

$$y_i = f(x_i) + \varepsilon_i, \qquad
f(x) = \sum_k \psi_k(x)\, w_k, \qquad
w \sim N\{0, Q(\tau, \kappa)^{-1}\},$$

with Gaussian errors $\varepsilon_i$. In one dimension, with
$\alpha = 2$, the smoothness is $\nu = \alpha - 1/2 = 3/2$, the range,
at which the correlation has fallen to about 0.13, is
$\rho = \sqrt{8\nu}/\kappa$, and the standard deviation is
$\sigma = 1/\sqrt{4 \kappa^3 \tau^2}$.

| Term | Meaning |
|:---|:---|
| $y_i$, $x_i$ | the response and the covariate of observation $i$ |
| $f$ | a smooth function, a Gaussian process with a Matérn covariance |
| $\psi_k$, $w_k$ | the mesh’s basis functions and their weights |
| $\tau$, $\kappa$ | the SPDE’s parameters; $\rho$ and $\sigma$, the range and standard deviation of $f$ |
| $\varepsilon_i$ | the measurement error |

The vignette follows the Gaussian process regression chapter of Wang et
al. (2018, ch. 8), whose examples are the strontium isotopes of fossil
shells (Bralower et al. 1997; Chaudhuri and Marron 1999), the
interpolation of a few points, and a smooth effect of age on the
survival of larynx cancer patients (Kardaun 1983); and the
non-stationary smoothing of Faraway (2020), whose standard deviation and
range vary along the interval (Yue et al. 2014). Smoothing with the SPDE
is also the subject of Gómez-Rubio (2020, sec. 9.4). The models are
fitted with integrated nested Laplace approximations (INLA, Rue et al.
2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and R
(R Core Team 2026), with meshes and basis functions from fmesher
(Lindgren 2026) and figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../29_gp_regression.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(fmesher)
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

The fossil and larynx data are distributed with brinla under the GNU
General Public License, so they are not part of this repository: this
vignette reads them from brinla’s repository, at a fixed commit, and
writes the CSV files that the Julia vignette reads (render this vignette
first), with 17 significant digits.

``` r
brinla <- "https://raw.githubusercontent.com/julianfaraway/brinla/80c4ea33c4319f194d9212e8b9dfde34396be662"
brinla_data <- function(name) {
    connection <- url(paste0(brinla, "/data/", name, ".rda"), "rb")
    compressed <- readBin(connection, "raw", 1e7)
    close(connection)
    data <- new.env()
    load(rawConnection(memDecompress(compressed, "unknown")), envir = data)
    data[[name]]
}
write_exact <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
fossil <- brinla_data("fossil")
larynx <- brinla_data("larynx")
write_exact(fossil, "../fossil.csv")
write_exact(larynx, "../larynx.csv")
fossil$y <- (fossil$sr - 0.7) * 100
c(shells = nrow(fossil), men = nrow(larynx))
```

    shells    men 
       106     90 

The ratio `sr` of strontium isotopes in 106 fossil shells varies with
their age, in millions of years (Bralower et al. 1997). As in the book,
the response is $y = 100\,(\text{sr} - 0.7)$:

``` r
ggplot(fossil, aes(age, y)) +
    geom_point() +
    labs(x = "age (million years)", y = "100 (sr - 0.7)") +
    theme_minimal()
```

<div id="fig-fossil-data">

![](29_gp_regression_files/figure-commonmark/fig-fossil-data-1.svg)

Figure 1: Strontium isotope ratios of the fossil shells against their
age.

</div>

## The model

### The mesh and the basis

The mesh has 25 equally spaced knots over the range of the ages, with
quadratic B-splines as its basis functions. `fm_basis` gives the matrix
$A$, with $A_{ik} = \psi_k(x_i)$, that maps the weights to the function
at the data:

``` r
mesh <- fm_mesh_1d(seq(min(fossil$age), max(fossil$age), length.out = 25), degree = 2)
A <- fm_basis(mesh, fossil$age)
c(basis_functions = fm_dof(mesh), observations = nrow(A))
```

    basis_functions    observations 
                 24             106 

### Two parameterisations

`inla.spde2.matern` parameterises the field by
$\log\tau = \log\tau_0 + \theta_1$ and
$\log\kappa = \log\kappa_0 + \theta_2$, the columns of its matrices
`B.tau` and `B.kappa`. With $\theta = 0$, $\tau_0$ and $\kappa_0$ give a
range of a quarter of the span of the ages and a standard deviation
equal to that of $y$, and $\theta$ has a vague normal prior, of
precision $10^{-4}$, as in the book:

``` r
nu <- 2 - 1 / 2
sigma0 <- sd(fossil$y)
rho0 <- 0.25 * (max(fossil$age) - min(fossil$age))
kappa0 <- sqrt(8 * nu) / rho0
tau0 <- 1 / sqrt(4 * kappa0^3 * sigma0^2)
spde <- inla.spde2.matern(mesh, alpha = 2, B.tau = cbind(log(tau0), 1, 0), B.kappa = cbind(log(kappa0), 0, 1),
                          theta.prior.prec = 1e-4)
```

`inla.spde2.pcmatern` parameterises it by its range and standard
deviation instead, with penalised complexity (PC) priors (Fuglstad et
al. 2019), here $P(\rho < 5) = 0.05$ and $P(\sigma > 2) = 0.05$:

``` r
spde_pc <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(5, 0.05), prior.sigma = c(2, 0.05))
```

The data enter through a stack, which holds the response, the matrix $A$
and the index of the weights, `field`; the formula has no intercept, as
the field is not constrained:

``` r
stack <- inla.stack(data = list(y = fossil$y), A = list(A), effects = list(field = seq_len(fm_dof(mesh))),
                    tag = "est")
fit_stack <- function(spde, stack, ...) {
    inla(y ~ -1 + f(field, model = spde), data = inla.stack.data(stack),
         control.predictor = list(A = inla.stack.A(stack), compute = TRUE), ...)
}
```

## Fitting the model

``` r
compute <- list(dic = TRUE, waic = TRUE)
fit_matern <- fit_stack(spde, stack, control.compute = compute)
fit_pc <- fit_stack(spde_pc, stack, control.compute = compute)
```

## Results

### Range and standard deviation

``` r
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
nominal range and variance of the field:

``` r
field <- inla.spde.result(fit_matern, "field", spde)
range_marginal <- inla.tmarginal(exp, field$marginals.log.range.nominal[[1]])
sd_marginal <- inla.tmarginal(function(x) exp(x / 2), field$marginals.log.variance.nominal[[1]])
rbind(range = unlist(inla.zmarginal(range_marginal, silent = TRUE))[c(1, 2, 3, 7)],
      sd = unlist(inla.zmarginal(sd_marginal, silent = TRUE))[c(1, 2, 3, 7)])
```

              mean        sd quant0.025 quant0.975
    range 30.63734 10.738383  15.243372  56.958608
    sd     3.29027  1.456872   1.391133   7.006536

and the PC parameterisation gives them directly:

``` r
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

``` r
data.frame(model = c("inla.spde2.matern", "inla.spde2.pcmatern"), DIC = c(fit_matern$dic$dic, fit_pc$dic$dic),
           WAIC = c(fit_matern$waic$waic, fit_pc$waic$waic))
```

                    model      DIC     WAIC
    1   inla.spde2.matern 21.34452 22.10201
    2 inla.spde2.pcmatern 21.30359 22.09270

The two parameterisations fit the data equally well, by DIC and WAIC,
but their priors differ, and so do the posteriors of the range and the
standard deviation. Under the PC priors the posterior of the range is
narrower, with a 95% credible interval from about 16 to 40 million years
against 15 to 57, and the standard deviation smaller, with a posterior
mean of about 2.4 against 3.3: the PC prior puts only 5% of its
probability on standard deviations above 2.

### The fitted curve

``` r
fitted <- fit_matern$summary.fitted.values[inla.stack.index(stack, "est")$data, ]
curve <- data.frame(age = fossil$age, mean = fitted$mean, lower = fitted$`0.025quant`, upper = fitted$`0.975quant`)
ggplot(curve, aes(age)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.25) +
    geom_line(aes(y = mean)) +
    geom_point(aes(y = y), data = fossil, size = 0.8) +
    labs(x = "age (million years)", y = "100 (sr - 0.7)") +
    theme_minimal()
```

<div id="fig-fossil">

![](29_gp_regression_files/figure-commonmark/fig-fossil-1.svg)

Figure 2: Strontium ratios against age, with the posterior mean of the
fitted curve and its 95% credible interval.

</div>

The fitted curve follows the rise and fall of the ratio with age, with
its trough near 115 million years.

## Interpolation with uncertainty

Six points on $[0, 1]$ are interpolated by a Gaussian process on a finer
mesh, of 100 knots, with priors $P(\rho < 0.05) = 0.1$ and
$P(\sigma > 5) = 0.05$, as in the book. The observations are treated as
almost exact: the log precision of the noise is fixed at 12, a standard
deviation of about 0.0025. The predictions at 101 points of a grid come
from a second stack, whose responses are missing, joined to that of the
data:

``` r
x <- c(0, 0.1, 0.2, 0.3, 0.7, 1)
y <- c(0, 0.5, 0, -0.5, 1, 0)
grid <- seq(0, 1, length.out = 101)
mesh_unit <- fm_mesh_1d(seq(0, 1, length.out = 100), degree = 2)
spde_unit <- inla.spde2.pcmatern(mesh_unit, alpha = 2, prior.range = c(0.05, 0.1), prior.sigma = c(5, 0.05))
weights <- list(field = seq_len(fm_dof(mesh_unit)))
stack_est <- inla.stack(data = list(y = y), A = list(fm_basis(mesh_unit, x)), effects = list(weights), tag = "est")
stack_pred <- inla.stack(data = list(y = NA), A = list(fm_basis(mesh_unit, grid)), effects = list(weights),
                         tag = "pred")
stack_all <- inla.stack(stack_est, stack_pred)
exact_noise <- list(hyper = list(prec = list(initial = 12, fixed = TRUE)))
fit_interpolation <- fit_stack(spde_unit, stack_all, control.family = exact_noise)
fit_interpolation$summary.hyperpar
```

                         mean        sd 0.025quant  0.5quant 0.975quant       mode
    Range for field 0.1752805 0.1329165 0.02094841 0.1402608  0.5110259 0.06308181
    Stdev for field 0.5885811 0.1986789 0.28375272 0.5601350  1.0570771 0.50810678

``` r
predicted <- fit_interpolation$summary.linear.predictor[inla.stack.index(stack_all, "pred")$data, ]
interpolated <- data.frame(x = grid, mean = predicted$mean, lower = predicted$`0.025quant`,
                           upper = predicted$`0.975quant`)
ggplot(interpolated, aes(x)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.25) +
    geom_line(aes(y = mean)) +
    geom_point(aes(x, y), data = data.frame(x = x, y = y)) +
    labs(x = "x", y = "y") +
    theme_minimal()
```

<div id="fig-interpolation">

![](29_gp_regression_files/figure-commonmark/fig-interpolation-1.svg)

Figure 3: The six points, and the posterior mean of the interpolating
process with its 95% credible interval.

</div>

The interpolating process passes through the six points, almost exactly,
and its uncertainty grows away from them, most in the gap between 0.3
and 0.7. Its range, with a posterior mean of about 0.18, is of the order
of the spacing of the points.

## A Gaussian process in a survival model

The survival times `time` of 90 men with cancer of the larynx, censored
when `delta` is 0, have a Weibull likelihood whose log hazard is a
smooth function of the men’s age at diagnosis (Wang et al. 2018, ch. 8),

$$h(t) = \alpha t^{\alpha - 1} \exp\{f(\text{age})\},$$

with $f$ a Matérn process on a 25-knot mesh over the ages, and priors
$P(\rho < 20) = 0.1$ and $P(\sigma > 10) = 0.05$. The model has no
intercept: the field includes it. The stack holds the times and the
censoring indicators, which the formula’s response, `inla.surv`, takes:

``` r
mesh_age <- fm_mesh_1d(seq(min(larynx$age), max(larynx$age), length.out = 25), degree = 2)
spde_age <- inla.spde2.pcmatern(mesh_age, alpha = 2, prior.range = c(20, 0.1), prior.sigma = c(10, 0.05))
stack_age <- inla.stack(data = list(time = larynx$time, delta = larynx$delta), A = list(fm_basis(mesh_age, larynx$age)),
                        effects = list(field = seq_len(fm_dof(mesh_age))), tag = "est")
fit_survival <- inla(inla.surv(time, delta) ~ -1 + f(field, model = spde_age), family = "weibullsurv",
                     data = inla.stack.data(stack_age), control.predictor = list(A = inla.stack.A(stack_age), compute = TRUE),
                     control.compute = compute)
fit_survival$summary.hyperpar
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
eta <- fit_survival$summary.linear.predictor[inla.stack.index(stack_age, "est")$data, ]
hazard <- data.frame(age = larynx$age, mean = eta$mean, lower = eta$`0.025quant`, upper = eta$`0.975quant`)
ggplot(hazard, aes(age)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.25) +
    geom_line(aes(y = mean)) +
    labs(x = "age at diagnosis", y = "log hazard") +
    theme_minimal()
```

<div id="fig-survival">

![](29_gp_regression_files/figure-commonmark/fig-survival-1.svg)

Figure 4: Log hazard against age at diagnosis, up to the Weibull
baseline: posterior mean and 95% credible interval.

</div>

The log hazard rises a little with the age at diagnosis, but its 95%
interval is wide and holds flat lines: the data say little about the
effect of age. The posterior of the field’s range lies mostly beyond the
45 years spanned by the ages, so that the field bends little, and the
Weibull shape $\alpha$ is close to 1, an exponential baseline.

## A non-stationary Gaussian process

A stationary process has the same standard deviation and range
everywhere. The function $f(x) = \sin^3(2\pi x^3)$ is smooth near 0 and
oscillates fast near 1, so no single range suits it (Faraway 2020). The
vignettes’ `generate_data.jl` simulates it at 100 points of $[0, 1]$,
with noise of standard deviation 0.2:

``` r
nonstationary <- read.csv("../nonstationary.csv")
mesh_ns <- fm_mesh_1d(seq(0, 1, by = 1 / 64))
A_ns <- fm_basis(mesh_ns, nonstationary$x)
stack_ns <- inla.stack(data = list(y = nonstationary$y), A = list(A_ns),
                       effects = list(field = seq_len(fm_dof(mesh_ns))), tag = "est")
```

The mesh has 65 knots and linear basis functions. A stationary fit, with
PC priors $P(\rho < 0.05) = 0.1$ and $P(\sigma > 2) = 0.05$:

``` r
spde_stationary <- inla.spde2.pcmatern(mesh_ns, alpha = 2, prior.range = c(0.05, 0.1), prior.sigma = c(2, 0.05))
fit_stationary <- fit_stack(spde_stationary, stack_ns, control.compute = compute)
fit_stationary$summary.hyperpar
```

                                                  mean         sd 0.025quant
    Precision for the Gaussian observations 22.8868400 3.59444693 16.5371905
    Range for field                          0.2473146 0.07676326  0.1374886
    Stdev for field                          0.4702041 0.13521124  0.2725716
                                              0.5quant 0.975quant       mode
    Precision for the Gaussian observations 22.6402668 30.6512541 22.2089268
    Range for field                          0.2340618  0.4358231  0.2075620
    Stdev for field                          0.4480696  0.7990194  0.4024767

### Local standard deviation and range

In a non-stationary model, the logarithms of the standard deviation and
of the range are smooth functions of $x$, combinations of a few
B-splines $b_j$ with coefficients $\theta$ (Lindgren et al. 2011; Yue et
al. 2014):

$$\log\sigma(x) = \log\sigma_0 + \sum_{j=1}^3 \theta_j b_j(x), \qquad
\log\rho(x) = \log\rho_0 + \sum_{j=1}^3 \theta_{3+j} b_j(x).$$

`fm_raw_basis` gives three quadratic B-splines on the interval, at the
mesh’s knots, and `inla.spde2.matern.sd.basis` turns these bases into
the matrices `B.tau` and `B.kappa` of `inla.spde2.matern`. The
coefficients have independent standard normal priors, around $\sigma_0$,
the standard deviation of the data rounded to two digits (so that the
Julia vignette takes the same value), and $\rho_0 = 0.25$:

``` r
splines <- as.matrix(fm_raw_basis(mesh_ns, type = "b.spline", n = 3, degree = 2))
sigma0_ns <- round(sd(nonstationary$y), 2)
rho0_ns <- 0.25
B <- inla.spde2.matern.sd.basis(mesh_ns, B.sd = cbind(log(sigma0_ns), splines), B.range = cbind(log(rho0_ns), splines))
spde_ns <- inla.spde2.matern(mesh_ns, alpha = 2, B.tau = B$B.tau, B.kappa = B$B.kappa, theta.prior.mean = rep(0, 6),
                             theta.prior.prec = 1)
fit_ns <- fit_stack(spde_ns, stack_ns, control.compute = compute)
fit_ns$summary.hyperpar
```

                                                   mean        sd 0.025quant
    Precision for the Gaussian observations 23.60333391 3.5878963 17.2509842
    Theta1 for field                        -0.94687725 0.8382559 -2.5797295
    Theta2 for field                         0.06701251 0.6640190 -1.2341028
    Theta3 for field                         0.30659853 0.5773052 -0.8076592
    Theta4 for field                         0.55585978 0.8060878 -0.9983551
    Theta5 for field                         0.54099709 0.7129798 -0.8702599
    Theta6 for field                        -0.51036452 0.5209314 -1.5199052
                                               0.5quant 0.975quant        mode
    Precision for the Gaussian observations 23.36189784 31.3419603 22.93390573
    Theta1 for field                        -0.95280402  0.7207712 -0.97771722
    Theta2 for field                         0.06490913  1.3803929  0.05615114
    Theta3 for field                         0.29910761  1.4652790  0.26705245
    Theta4 for field                         0.54487403  2.1752192  0.49783858
    Theta5 for field                         0.54360865  1.9370125  0.55449657
    Theta6 for field                        -0.51577861  0.5311581 -0.53876606

``` r
data.frame(model = c("stationary", "non-stationary"), DIC = c(fit_stationary$dic$dic, fit_ns$dic$dic),
           WAIC = c(fit_stationary$waic$waic, fit_ns$waic$waic))
```

               model        DIC       WAIC
    1     stationary  -6.233749  -5.100135
    2 non-stationary -11.455835 -12.122809

DIC and WAIC prefer the non-stationary model, by about 5 and 7. Its
coefficients of the log range fall along the interval, from positive to
negative: the range shrinks where the function oscillates fastest. Its
fit is smoother where the function is flat, and follows the minimum near
0.9 more closely than the stationary fit
(<a href="#fig-nonstationary" class="quarto-xref">Figure 5</a>).

``` r
rows <- inla.stack.index(stack_ns, "est")$data
fits_ns <- data.frame(x = nonstationary$x, stationary = fit_stationary$summary.fitted.values$mean[rows],
                      nonstationary = fit_ns$summary.fitted.values$mean[rows])
ggplot(fits_ns, aes(x)) +
    geom_point(aes(y = y), data = nonstationary, colour = "grey60", size = 0.8) +
    geom_line(aes(y = f), data = nonstationary, linetype = "dashed") +
    geom_line(aes(y = stationary), colour = "grey50") +
    geom_line(aes(y = nonstationary)) +
    labs(x = "x", y = "f(x)") +
    theme_minimal()
```

<div id="fig-nonstationary">

![](29_gp_regression_files/figure-commonmark/fig-nonstationary-1.svg)

Figure 5: The noisy function (points), the true function (dashed), and
the posterior means of the stationary (grey) and non-stationary (black)
fits.

</div>

### Credible bands for the local range

The local standard deviation and range are functions of the coefficients
$\theta$, so their posteriors come from joint samples of the
hyperparameters, which `inla.hyperpar.sample` draws, on the internal
scale, with R’s random numbers:

``` r
set.seed(20261204)
theta <- inla.hyperpar.sample(4000, fit_ns, intern = TRUE)[, -1]
local_band <- function(offset, columns) {
    values <- exp(offset + splines %*% t(theta[, columns]))
    data.frame(x = mesh_ns$loc, median = apply(values, 1, median),
               lower = apply(values, 1, quantile, 0.025), upper = apply(values, 1, quantile, 0.975))
}
bands <- rbind(cbind(quantity = "standard deviation", local_band(log(sigma0_ns), 1:3)),
               cbind(quantity = "range", local_band(log(rho0_ns), 4:6)))
bands$quantity <- factor(bands$quantity, levels = c("standard deviation", "range"))
```

``` r
ggplot(bands, aes(x)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.25) +
    geom_line(aes(y = median)) +
    facet_wrap(~ quantity, scales = "free_y") +
    labs(x = "x", y = NULL) +
    theme_minimal()
```

<div id="fig-bands">

![](29_gp_regression_files/figure-commonmark/fig-bands-1.svg)

Figure 6: Posterior medians and 95% credible bands of the local standard
deviation and range of the non-stationary process.

</div>

The local standard deviation grows along the interval, from about 0.17
near 0, where the function is flat, to about 0.6 near 1, and the local
range falls, from about 0.45 to about 0.15, where the function
oscillates fastest. The bands are wide: 100 noisy points say only
roughly how the smoothness changes.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds of R-INLA and fmesher
that carry those fixes. This section refits the models with the forked
builds, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked builds through
the environment variable `INLA_FORK_LIB` (see the vignettes’ README),
and writes the summaries of both builds’ fits for the Julia vignette’s
comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(matern = fit_matern, pc = fit_pc, interpolation = fit_interpolation, survival = fit_survival,
                      stationary = fit_stationary, nonstationary = fit_ns)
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
forked <- with_rinla_fork(function(fossil, larynx, nonstationary) {
    library(fmesher)
    fit_stack <- function(spde, stack, ...) {
        inla(y ~ -1 + f(field, model = spde), data = inla.stack.data(stack),
             control.predictor = list(A = inla.stack.A(stack), compute = TRUE), ...)
    }
    compute <- list(dic = TRUE, waic = TRUE)
    mesh <- fm_mesh_1d(seq(min(fossil$age), max(fossil$age), length.out = 25), degree = 2)
    stack <- inla.stack(data = list(y = fossil$y), A = list(fm_basis(mesh, fossil$age)),
                        effects = list(field = seq_len(fm_dof(mesh))), tag = "est")
    nu <- 2 - 1 / 2
    sigma0 <- sd(fossil$y)
    rho0 <- 0.25 * (max(fossil$age) - min(fossil$age))
    kappa0 <- sqrt(8 * nu) / rho0
    tau0 <- 1 / sqrt(4 * kappa0^3 * sigma0^2)
    spde <- inla.spde2.matern(mesh, alpha = 2, B.tau = cbind(log(tau0), 1, 0), B.kappa = cbind(log(kappa0), 0, 1),
                              theta.prior.prec = 1e-4)
    spde_pc <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(5, 0.05), prior.sigma = c(2, 0.05))
    x <- c(0, 0.1, 0.2, 0.3, 0.7, 1)
    mesh_unit <- fm_mesh_1d(seq(0, 1, length.out = 100), degree = 2)
    spde_unit <- inla.spde2.pcmatern(mesh_unit, alpha = 2, prior.range = c(0.05, 0.1), prior.sigma = c(5, 0.05))
    weights <- list(field = seq_len(fm_dof(mesh_unit)))
    stack_all <- inla.stack(
        inla.stack(data = list(y = c(0, 0.5, 0, -0.5, 1, 0)), A = list(fm_basis(mesh_unit, x)), effects = list(weights),
                   tag = "est"),
        inla.stack(data = list(y = NA), A = list(fm_basis(mesh_unit, seq(0, 1, length.out = 101))),
                   effects = list(weights), tag = "pred"))
    mesh_age <- fm_mesh_1d(seq(min(larynx$age), max(larynx$age), length.out = 25), degree = 2)
    spde_age <- inla.spde2.pcmatern(mesh_age, alpha = 2, prior.range = c(20, 0.1), prior.sigma = c(10, 0.05))
    stack_age <- inla.stack(data = list(time = larynx$time, delta = larynx$delta),
                            A = list(fm_basis(mesh_age, larynx$age)),
                            effects = list(field = seq_len(fm_dof(mesh_age))), tag = "est")
    mesh_ns <- fm_mesh_1d(seq(0, 1, by = 1 / 64))
    stack_ns <- inla.stack(data = list(y = nonstationary$y), A = list(fm_basis(mesh_ns, nonstationary$x)),
                           effects = list(field = seq_len(fm_dof(mesh_ns))), tag = "est")
    spde_stationary <- inla.spde2.pcmatern(mesh_ns, alpha = 2, prior.range = c(0.05, 0.1), prior.sigma = c(2, 0.05))
    splines <- as.matrix(fm_raw_basis(mesh_ns, type = "b.spline", n = 3, degree = 2))
    B <- inla.spde2.matern.sd.basis(mesh_ns, B.sd = cbind(log(round(sd(nonstationary$y), 2)), splines),
                                    B.range = cbind(log(0.25), splines))
    spde_ns <- inla.spde2.matern(mesh_ns, alpha = 2, B.tau = B$B.tau, B.kappa = B$B.kappa, theta.prior.mean = rep(0, 6),
                                 theta.prior.prec = 1)
    fits <- list(
        matern = fit_stack(spde, stack, control.compute = compute),
        pc = fit_stack(spde_pc, stack, control.compute = compute),
        interpolation = fit_stack(spde_unit, stack_all,
                                  control.family = list(hyper = list(prec = list(initial = 12, fixed = TRUE)))),
        survival = inla(inla.surv(time, delta) ~ -1 + f(field, model = spde_age), family = "weibullsurv",
                        data = inla.stack.data(stack_age),
                        control.predictor = list(A = inla.stack.A(stack_age), compute = TRUE), control.compute = compute),
        stationary = fit_stack(spde_stationary, stack_ns, control.compute = compute),
        nonstationary = fit_stack(spde_ns, stack_ns, control.compute = compute))
    list(fits = fits, build = rinla_build())
}, fossil = fossil, larynx = larynx, nonstationary = nonstationary)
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
deviations of the hyperparameters, in units of the forked builds’
posterior standard deviations (the models have no fixed effects):

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|  | matern | pc | interpolation | survival | stationary | nonstationary |
|:---|---:|---:|---:|---:|---:|---:|
| log marginal likelihood | -1.8e-03 | 4.3e-06 | -8.3e-06 | 3.4e+00 | 2.6e-07 | 4.3e-06 |
| hyperparameters (sd) | 6.1e-03 | 2.0e-05 | 1.3e-05 | 8.1e-03 | 7.1e-06 | 6.3e-06 |

Most fits differ only in their last digits, through the fixes of the
skewness correction of the hyperparameters’ standard deviations ([R-INLA
bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
and, for Gaussian data, of the log posterior of the hyperparameters
([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)).
Three other fixes account for the larger differences, as refits with the
official program plus one fix, with earlier forks, or with the forked R
package and the official program, show:

- The Weibull model’s log marginal likelihood is higher by
  $\lambda - \log \lambda \approx 3.39$, for the PC prior’s rate
  $\lambda = 5$: the official build’s PC prior on the Weibull shape adds
  $\lambda$ where its density has $\log \lambda$ ([R-INLA bug
  029](https://github.com/ecorecipes/r-inla/tree/fix/029-pc-alphaw-lambda-not-log-lambda)).
  The constant does not change the posterior, but through the rounding
  of R-INLA’s optimisation it moves the summaries of the flat posterior
  of the range, by up to 0.04 posterior standard deviations. The fix of
  the censored terms of survival likelihoods, which the forked build
  takes from the log survival function rather than from differences of
  the distribution function ([R-INLA bug
  126](https://github.com/ecorecipes/r-inla/tree/fix/126-survival-truncation-precision-loss)),
  moves them back by about as much, so that the builds differ by 8e-3.
- The fit of `inla.spde2.matern` differs by up to 6e-3 posterior
  standard deviations: in one dimension, the official R package computes
  the default prior mean of $\theta$ with the $4\pi$ of the
  two-dimensional SPDE ([R-INLA bug
  065](https://github.com/ecorecipes/r-inla/tree/fix/065-spde2-matern-default-prior-1d)),
  which makes it $-1.24$ rather than $-0.61$ for $\theta_1$. The
  non-stationary model gives its coefficients a prior mean of its own,
  and is not affected.

## Summary

In this vignette we:

1.  Read the fossil and larynx data, and the simulated function of
    varying smoothness.
2.  Represented a Gaussian process with a Matérn covariance by the SPDE
    on a mesh of an interval, with its basis matrix and a stack.
3.  Fitted it with two parameterisations, `B.tau` and `B.kappa` with
    vague priors, and the range and standard deviation with PC priors,
    and turned the first into the range and standard deviation.
4.  Interpolated six points, with predictions from a stack of missing
    responses.
5.  Gave a Weibull survival model a smooth effect of age.
6.  Let the standard deviation and the range of a process vary along the
    interval through B-spline bases, and drew credible bands for them.
7.  Refitted the models with the forked builds of R-INLA and fmesher,
    and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bralower1997mid" class="csl-entry">

Bralower, T. J., P. D. Fullagar, C. K. Paull, G. S. Dwyer, and R. M.
Leckie. 1997. “Mid-Cretaceous Strontium-Isotope Stratigraphy of Deep-Sea
Sections.” *Geological Society of America Bulletin* 109 (11): 1421–42.
[https://doi.org/10.1130/0016-7606(1997)109\<1421:MCSISO\>2.3.CO;2](https://doi.org/10.1130/0016-7606(1997)109<1421:MCSISO>2.3.CO;2).

</div>

<div id="ref-chaudhuri1999sizer" class="csl-entry">

Chaudhuri, Probal, and J. S. Marron. 1999. “SiZer for Exploration of
Structures in Curves.” *Journal of the American Statistical Association*
94 (447): 807–23. <https://doi.org/10.1080/01621459.1999.10474186>.

</div>

<div id="ref-faraway2020non" class="csl-entry">

Faraway, Julian. 2020. *Non-Stationary Smoothing with Gaussian Process
Regression Using INLA*. Brinla examples.
<https://julianfaraway.github.io/brinla/examples/nonstat.html>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-kardaun1983statistical" class="csl-entry">

Kardaun, O. 1983. “Statistical Survival Analysis of Male Larynx-Cancer
Patients - a Case Study.” *Statistica Neerlandica* 37 (3): 103–25.
<https://doi.org/10.1111/j.1467-9574.1983.tb00806.x>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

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

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

<div id="ref-yue2014bayesian" class="csl-entry">

Yue, Yu Ryan, Daniel Simpson, Finn Lindgren, and Håvard Rue. 2014.
“Bayesian Adaptive Smoothing Splines Using Stochastic Differential
Equations.” *Bayesian Analysis* 9 (2): 397–424.
<https://doi.org/10.1214/13-BA866>.

</div>

</div>
