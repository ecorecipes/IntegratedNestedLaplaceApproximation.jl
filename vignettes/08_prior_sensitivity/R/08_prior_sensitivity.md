# Prior sensitivity, updating and joint priors, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The dose–response curve](#the-doseresponse-curve)
  - [The plates’ variation](#the-plates-variation)
- [Sensitivity to the prior](#sensitivity-to-the-prior)
  - [Priors and posteriors on the internal
    scale](#priors-and-posteriors-on-the-internal-scale)
  - [Hellinger distances](#hellinger-distances)
- [Updating with new data](#updating-with-new-data)
- [A joint prior](#a-joint-prior)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

The prior of a hyperparameter, such as the precision of a random effect,
can matter in a hierarchical model, as the data inform it only through
the effects, which are themselves unobserved. A **sensitivity analysis**
refits the model under other priors and compares the posteriors. Roos
and Held (2011) measure the change by the **Hellinger distance** between
two densities $f$ and $g$,

$$H(f, g) = \left\{1 - \int \sqrt{f(x)\, g(x)}\, dx\right\}^{1/2},$$

which lies between 0 (the same density) and 1 (densities without common
support), and relate the distance between two posteriors to that between
their priors, $S = H(\text{posteriors}) / H(\text{priors})$: a ratio
near 1 means that the posterior moves as much as the prior, one near 0
that the data dominate (Roos et al. 2015). The same machinery updates a
fit with new data, the posterior of one fit’s hyperparameters being the
prior of the next, and lets a prior be given jointly for several
hyperparameters.

| Term | Meaning |
|:---|:---|
| $y_{ij}$ | the revertant colonies on plate $j$ at dose $i$ |
| $\alpha$, $\beta$, $\gamma$ | the coefficients of the dose–response curve |
| $\lambda_{ij}$, $\tau$ | the plates’ random effects, and their precision |
| $\theta = \log\tau$ | the precision on R-INLA’s internal scale |
| $H$, $S$ | the Hellinger distance, and the ratio of the posteriors’ to the priors’ |

The vignette follows the sensitivity analyses of Gómez-Rubio (2020, sec.
5.5) and Roos and Held (2011) on the “Salm” example of the BUGS examples
(Lunn et al. 2000; Goudie et al. 2020): the dose–response of salmonella
to quinoline, with extra-Poisson variation between plates (Breslow
1984). The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026;
van Niekerk et al. 2023) and R (R Core Team 2026), with figures drawn by
ggplot2 (Wickham 2016). The [Julia
vignette](../08_prior_sensitivity.qmd) fits the same models with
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

In an Ames assay of mutagenicity, the revertant colonies of TA98
salmonella (`y`) were counted on three plates at each of six doses of
quinoline (`dose`: 0, 10, 33, 100, 333 and 1000 µg per plate) (Breslow
1984). R-INLA distributes the data as `Salm`, with an index of the
plates (`rand`); the vignettes’ `export_data.R` exports them, with the
covariate $\log(\text{dose} + 10)$ of the dose–response curve (`ldose`).
As in the BUGS example, the linear term of the dose is in thousands of
µg (`dose1000`):

``` r
salm <- read.csv("../salm.csv")
salm$dose1000 <- salm$dose / 1000
salm$plate <- (salm$rand - 1) %% 3 + 1
head(salm, 4)
```

       y dose rand    ldose dose1000 plate
    1 15    0    1 2.302585     0.00     1
    2 21    0    2 2.302585     0.00     2
    3 29    0    3 2.302585     0.00     3
    4 16   10    4 2.995732     0.01     1

``` r
doses <- sort(unique(salm$dose))
ggplot(salm, aes(ldose, y)) +
    geom_point() +
    scale_x_continuous(breaks = log(doses + 10), labels = doses) +
    labs(x = "dose of quinoline (micrograms per plate, on a log(dose + 10) scale)", y = "revertant colonies") +
    theme_minimal()
```

<div id="fig-salm">

![](08_prior_sensitivity_files/figure-commonmark/fig-salm-1.svg)

Figure 1: Revertant colonies of salmonella on three plates at each dose
of quinoline.

</div>

## The model

The counts are Poisson, with a log mean that follows the dose–response
curve that theory suggests, and an effect of each plate for the extra
variation (Breslow 1984):

$$y_{ij} \sim \text{Poisson}(\mu_{ij}), \qquad
\log\mu_{ij} = \alpha + \beta \log(x_i + 10) + \gamma\, x_i/1000 + \lambda_{ij}, \qquad
\lambda_{ij} \sim N(0, \tau^{-1}).$$

The BUGS example gives the coefficients normal priors of precision
$10^{-6}$, and $\tau$ a gamma prior of shape and rate 0.001, which on
R-INLA’s internal scale, $\theta = \log\tau$, is the `loggamma` prior:

``` r
fixed <- list(prec.intercept = 1e-6, prec = 1e-6)
bugs <- list(prec = list(prior = "loggamma", param = c(0.001, 0.001)))
formula <- y ~ ldose + dose1000 + f(rand, model = "iid", hyper = bugs)
```

## Fitting the model

``` r
fit <- inla(formula, family = "poisson", data = salm, control.fixed = fixed)
```

## Results

### The dose–response curve

``` r
fit$summary.fixed
```

                      mean        sd 0.025quant   0.5quant 0.975quant       mode
    (Intercept)  2.1644589 0.3663680  1.4346657  2.1653694  2.8887694  2.1652622
    ldose        0.3132873 0.0997995  0.1144821  0.3134859  0.5110814  0.3135008
    dose1000    -0.9815152 0.4413197 -1.8562194 -0.9826864 -0.1007272 -0.9827393
                         kld
    (Intercept) 5.154029e-10
    ldose       5.281631e-09
    dose1000    1.407599e-08

The number of colonies rises with the dose at first, through
$\beta \log(x + 10)$, and falls at the largest doses, through
$\gamma < 0$, as quinoline becomes toxic.

### The plates’ variation

``` r
fit$summary.hyperpar
```

                           mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for rand 20.33816 16.99537   5.236503 15.92215   60.78333 11.31195

``` r
sd_marginal <- function(fit) inla.tmarginal(function(t) 1 / sqrt(t), fit$marginals.hyperpar[[1]])
unlist(inla.zmarginal(sd_marginal(fit), silent = TRUE))
```

          mean         sd quant0.025  quant0.25   quant0.5  quant0.75 quant0.975 
    0.25865915 0.07787151 0.12788792 0.20417464 0.25043044 0.30376937 0.43587284 

The standard deviation $\sigma = 1/\sqrt{\tau}$ of the plates’ effects
has a posterior mean of about 0.26: plates at the same dose differ by
about a quarter in their expected counts.

## Sensitivity to the prior

The gamma prior of the BUGS example is one of many vague choices. Here
the model is refitted with R-INLA’s default gamma prior (shape 1, rate
$5 \times 10^{-5}$), and with penalised complexity (PC) priors (Simpson
et al. 2017) that give $\sigma$ an upper limit $U$ of 0.1, 1 or 10,
exceeded with probability 0.01:

``` r
priors <- list("gamma(0.001, 0.001)" = list(prior = "loggamma", param = c(0.001, 0.001)),
               "gamma(1, 5e-05)" = list(prior = "loggamma", param = c(1, 5e-5)),
               "PC(0.1, 0.01)" = list(prior = "pc.prec", param = c(0.1, 0.01)),
               "PC(1, 0.01)" = list(prior = "pc.prec", param = c(1, 0.01)),
               "PC(10, 0.01)" = list(prior = "pc.prec", param = c(10, 0.01)))
fits <- lapply(priors, function(p) {
    inla(y ~ ldose + dose1000 + f(rand, model = "iid", hyper = list(prec = p)), family = "poisson", data = salm,
         control.fixed = fixed)
})
t(sapply(fits, function(fit) {
    s <- inla.zmarginal(sd_marginal(fit), silent = TRUE)
    c(sigma_mean = s$mean, sigma_lower = s$quant0.025, sigma_upper = s$quant0.975,
      gamma_mean = fit$summary.fixed["dose1000", "mean"], gamma_sd = fit$summary.fixed["dose1000", "sd"])
}))
```

                        sigma_mean sigma_lower sigma_upper gamma_mean  gamma_sd
    gamma(0.001, 0.001)  0.2586591  0.12788792   0.4358728 -0.9815152 0.4413197
    gamma(1, 5e-05)      0.2049953  0.07006984   0.3651673 -0.9872615 0.3877396
    PC(0.1, 0.01)        0.0925754  0.01623495   0.2073140 -1.0045177 0.2938103
    PC(1, 0.01)          0.2536414  0.12973094   0.4172335 -0.9816712 0.4347016
    PC(10, 0.01)         0.2787403  0.14452475   0.4666118 -0.9800947 0.4634044

The density of $\sigma = e^{-\theta/2}$ is that of $\theta$ at
$-2\log\sigma$, times $|d\theta/d\sigma| = 2/\sigma$:

``` r
sigma_density <- function(fit, sigma) {
    m <- fit$internal.marginals.hyperpar[[1]]
    theta <- -2 * log(sigma)
    limits <- inla.qmarginal(c(1e-6, 1 - 1e-6), m)
    ifelse(theta >= limits[1] & theta <= limits[2], inla.dmarginal(theta, m) * 2 / sigma, 0)
}
sigma <- seq(0.002, 0.8, length.out = 400)
densities <- do.call(rbind, lapply(names(fits), function(k) {
    data.frame(sigma = sigma, density = sigma_density(fits[[k]], sigma), prior = k)
}))
densities$prior <- factor(densities$prior, levels = names(priors))
ggplot(densities, aes(sigma, density, colour = prior)) +
    geom_line() +
    scale_colour_viridis_d(end = 0.9) +
    labs(x = expression(sigma), y = "posterior density", colour = NULL) +
    theme_minimal()
```

<div id="fig-sigma">

![](08_prior_sensitivity_files/figure-commonmark/fig-sigma-1.svg)

Figure 2: Posterior densities of the standard deviation of the plates’
effects under five priors.

</div>

The gamma prior of the BUGS example and the PC priors with $U = 1$ and
10 give posterior means of $\sigma$ between 0.25 and 0.28, and almost
the same dose–response curve. R-INLA’s default gamma prior, which
favours large precisions, lowers the posterior mean of $\sigma$ to about
0.20. The PC prior with $U = 0.1$, which makes $\sigma$ very probably
smaller than 0.1, conflicts with the data: it pulls the posterior mean
of $\sigma$ down to about 0.09, and narrows the posterior of $\gamma$,
whose standard deviation falls from 0.44 to 0.29, as the counts then
look less overdispersed than they are.

### Priors and posteriors on the internal scale

R-INLA works with $\theta = \log\tau$, on which each prior has its own
density. A gamma prior with shape $a$ and rate $b$ on $\tau$ has
$\log\pi(\theta) = a\log b - \log\Gamma(a) + a\theta - b e^\theta$, and
the PC prior $P(\sigma > U) = \alpha$, an exponential prior of rate
$\lambda = -\log(\alpha)/U$ on $\sigma = e^{-\theta/2}$, has
$\log\pi(\theta) = \log(\lambda/2) - \theta/2 - \lambda e^{-\theta/2}$.
`inla.priors.used` lists the priors of a fit:

``` r
inla.priors.used(fits[["PC(1, 0.01)"]])
```

    section=[family]
        tag=[INLA.Data1] component=[poisson]
    section=[fixed]
        tag=[(Intercept)] component=[(Intercept)]
            beta:
                parameter=[(Intercept)]
                prior=[normal]
                param=[0e+00, 1e-06]
        tag=[ldose] component=[ldose]
            beta:
                parameter=[ldose]
                prior=[normal]
                param=[0e+00, 1e-06]
        tag=[dose1000] component=[dose1000]
            beta:
                parameter=[dose1000]
                prior=[normal]
                param=[0e+00, 1e-06]
    section=[random]
        tag=[rand] component=[rand]
            theta1:
                parameter=[log precision]
                prior=[pc.prec]
                param=[1.00, 0.01]
            group.theta1:
                parameter=[logit correlation]
                prior=[normal]
                param=[0.0, 0.2]

``` r
log_prior <- function(p, theta) {
    if (p$prior == "loggamma") {
        a <- p$param[1]
        b <- p$param[2]
        a * log(b) - lgamma(a) + a * theta - b * exp(theta)
    } else {
        lambda <- -log(p$param[2]) / p$param[1]
        log(lambda / 2) - theta / 2 - lambda * exp(-theta / 2)
    }
}
```

``` r
theta <- seq(-2, 14, by = 0.02)
curves <- do.call(rbind, lapply(names(fits), function(k) {
    m <- inla.smarginal(fits[[k]]$internal.marginals.hyperpar[[1]])
    rbind(data.frame(theta = theta, density = exp(log_prior(priors[[k]], theta)), prior = k, kind = "prior"),
          data.frame(theta = m$x, density = m$y, prior = k, kind = "posterior"))
}))
curves$prior <- factor(curves$prior, levels = names(priors))
ggplot(curves, aes(theta, density, linetype = kind)) +
    geom_line() +
    facet_wrap(~ prior, ncol = 3) +
    scale_linetype_manual(values = c(prior = "dashed", posterior = "solid")) +
    labs(x = expression(theta == log(tau)), y = "density", linetype = NULL) +
    theme_minimal()
```

<div id="fig-internal">

![](08_prior_sensitivity_files/figure-commonmark/fig-internal-1.svg)

Figure 3: Prior (dashed) and posterior (solid) densities of
$\theta = \log\tau$ under each prior.

</div>

On the internal scale the gamma prior of the BUGS example is almost flat
where the data put the posterior, and the PC priors with $U = 1$ and 10
are wide there, so that the posterior follows the data. R-INLA’s default
gamma prior puts its mass on precisions near $e^{10}$, far above those
the data support, and the PC prior with $U = 0.1$ on precisions above
$e^{4.6}$: both pull the posterior up, and give it a long upper tail.

### Hellinger distances

The Hellinger distances to the fit under the BUGS prior, between the
priors of $\theta$, between its posteriors and between the posteriors of
$\gamma$, and the ratio $S$ for $\theta$ (Roos and Held 2011). The
integrals are sums over fine grids; the posterior densities,
interpolated between the points at which they are tabulated, are first
normalised on the grid, so that rounding does not swamp the smallest
distances:

``` r
hellinger <- function(f, g, step) sqrt(max(0, 1 - sum(sqrt(f * g)) * step))
grid_density <- function(m, x) {
    limits <- inla.qmarginal(c(1e-6, 1 - 1e-6), m)
    d <- ifelse(x >= limits[1] & x <= limits[2], inla.dmarginal(x, m), 0)
    d / (sum(d) * (x[2] - x[1]))
}
hellinger_marginals <- function(m1, m2) {
    limits <- range(inla.qmarginal(c(1e-6, 1 - 1e-6), m1), inla.qmarginal(c(1e-6, 1 - 1e-6), m2))
    x <- seq(limits[1], limits[2], length.out = 4001)
    hellinger(grid_density(m1, x), grid_density(m2, x), x[2] - x[1])
}
prior_grid <- seq(-15, 25, by = 0.005)
base <- names(priors)[1]
distances <- t(sapply(names(priors)[-1], function(k) {
    h_prior <- hellinger(exp(log_prior(priors[[base]], prior_grid)), exp(log_prior(priors[[k]], prior_grid)), 0.005)
    h_theta <- hellinger_marginals(fits[[base]]$internal.marginals.hyperpar[[1]],
                                   fits[[k]]$internal.marginals.hyperpar[[1]])
    h_gamma <- hellinger_marginals(fits[[base]]$marginals.fixed$dose1000, fits[[k]]$marginals.fixed$dose1000)
    c(H_prior = h_prior, H_theta = h_theta, S = h_theta / h_prior, H_gamma = h_gamma)
}))
round(distances, 3)
```

                    H_prior H_theta     S H_gamma
    gamma(1, 5e-05)   0.991   0.269 0.272   0.060
    PC(0.1, 0.01)     0.986   0.772 0.783   0.186
    PC(1, 0.01)       0.960   0.035 0.036   0.008
    PC(10, 0.01)      0.948   0.095 0.100   0.023

Every prior is far from the BUGS prior, at Hellinger distances above
0.94. Yet the posteriors of $\theta$ under the PC priors with $U = 1$
and 10 are close to the BUGS prior’s ($S$ of about 0.03 and 0.1), and
those of $\gamma$ almost the same: for these priors the data dominate.
R-INLA’s default moves the posterior of $\theta$ about a quarter as far
as its prior ($S \approx 0.27$), and the PC prior with $U = 0.1$ nearly
as far ($S \approx 0.78$), which moves the posterior of $\gamma$ too
($H \approx 0.19$).

## Updating with new data

`control.update = list(result = fit)` gives a new fit the posterior of
an earlier fit’s hyperparameters as their joint prior, in place of their
own priors. Only the hyperparameters carry over: the other parameters
start again from their own priors. It therefore updates exactly a model
whose other parameters are specific to each data set. Suppose that the
plates were processed in two experiments, the first plate at each dose
in one and the other two in another, each with its own dose–response
curve but the same variation between plates. The first experiment’s
posterior of $\theta$ is the second’s prior:

``` r
salm$second <- as.numeric(salm$plate > 1)
fit_first <- inla(formula, family = "poisson", data = salm[salm$second == 0, ], control.fixed = fixed)
fit_second <- inla(y ~ ldose + dose1000 + f(rand, model = "iid"), family = "poisson", data = salm[salm$second == 1, ],
                   control.fixed = fixed, control.update = list(result = fit_first))
```

Fitting both experiments at once, with a curve for each, gives nearly
the same posterior of the precision:

``` r
fit_both <- inla(y ~ second * (ldose + dose1000) + f(rand, model = "iid", hyper = bugs), family = "poisson",
                 data = salm, control.fixed = fixed)
rbind("first experiment" = fit_first$summary.hyperpar, "second, updated" = fit_second$summary.hyperpar,
      "both at once" = fit_both$summary.hyperpar)[, c("mean", "sd", "0.025quant", "0.5quant", "0.975quant")]
```

                         mean       sd 0.025quant  0.5quant 0.975quant
    first experiment 305.2489 505.5562   3.395252 106.18257  1877.6527
    second, updated  105.5150 248.0233   7.491833  37.24341   539.1815
    both at once     107.4100 234.1775   8.554539  40.57631   558.1859

With six counts the first experiment says little about the precision:
its posterior is very wide. The updated posterior is close to that of
the joint fit, with posterior medians within about a tenth of each
other; the differences come from the skewed Gaussian approximation of
the first experiment’s posterior that the update passes on. With a curve
for each experiment, part of the variation between plates becomes
variation between the experiments, so that the precision is larger than
in the first model.

## A joint prior

A prior can also be given for several hyperparameters jointly, by its
log density on the internal scale: `control.expert = list(jp = ...)`
takes it from `inla.jp.define`, in place of all their own priors. Add to
the model an effect $u_i \sim N(0, \tau_u^{-1})$ of each dose, for lack
of fit of the dose–response curve, beside the plates’ effects. A natural
joint prior is on the total standard deviation
$s = (\sigma_\lambda^2 + \sigma_u^2)^{1/2}$ and the share of the
variance between doses, $p = \sigma_u^2/s^2$, in the spirit of Fuglstad
et al. (2020): here a PC prior on $s$ with $P(s > 1) = 0.01$, an
exponential density of rate $\kappa = -\log 0.01$, and a uniform prior
on $p$. With $\theta_1 = \log\tau_\lambda$ and $\theta_2 = \log\tau_u$,
the change of variables gives

$$\log\pi(\theta_1, \theta_2) = \log\kappa - \kappa s - \theta_1 - \theta_2 - \log 2 - 3\log s,
\qquad s = \left(e^{-\theta_1} + e^{-\theta_2}\right)^{1/2}.$$

The hyperparameters are in the order of the model’s, the plates’ first:

``` r
salm$dose_id <- match(salm$dose, doses)
joint_prior <- inla.jp.define(function(theta, theta.desc = NULL) {
    kappa <- -log(0.01)
    s <- sqrt(exp(-theta[1]) + exp(-theta[2]))
    log(kappa) - kappa * s - theta[1] - theta[2] - log(2) - 3 * log(s)
})
fit_joint <- inla(y ~ ldose + dose1000 + f(rand, model = "iid") + f(dose_id, model = "iid"), family = "poisson",
                  data = salm, control.fixed = fixed, control.expert = list(jp = joint_prior))
fit_joint$summary.hyperpar
```

                              mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for rand    25.60972  17.0864   6.968601 21.20812   70.72113 14.89536
    Precision for dose_id 81.37370 137.7572   5.543780 42.09128  405.98802 13.96261

``` r
sapply(fit_joint$marginals.hyperpar, function(m) inla.emarginal(function(t) 1 / sqrt(t), m))
```

       Precision for rand Precision for dose_id 
                0.2253507             0.1754551 

The plates’ standard deviation, about 0.23, is a little smaller than
without the doses’ effects, which take up some of the variation, with a
standard deviation of about 0.18. With six doses the data say little
about the latter: its precision’s posterior is wide.

As a check of the construction, the same steps for the plates’ effects
alone, a PC prior on $\sigma_\lambda = e^{-\theta/2}$, give a joint
prior of one hyperparameter that reproduces R-INLA’s own `pc.prec`:

``` r
pc_by_hand <- inla.jp.define(function(theta, theta.desc = NULL) {
    lambda <- -log(0.01)
    log(lambda / 2) - theta[1] / 2 - lambda * exp(-theta[1] / 2)
})
fit_by_hand <- inla(y ~ ldose + dose1000 + f(rand, model = "iid"), family = "poisson", data = salm,
                    control.fixed = fixed, control.expert = list(jp = pc_by_hand))
compare <- function(fit) c(unlist(fit$summary.hyperpar[1, c("mean", "sd")]), mlik = unname(fit$mlik[1, 1]))
rbind("joint prior" = compare(fit_by_hand), "pc.prec" = compare(fits[["PC(1, 0.01)"]]))
```

                    mean       sd      mlik
    joint prior 20.55586 15.99432 -91.07746
    pc.prec     20.55588 15.99439 -91.07746

The two fits agree to about five significant digits.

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
comparison.

``` r
source("../../rinla_builds.R")
official_fits <- c(list(bugs = fit), setNames(fits[-1], c("default", "pc_0.1", "pc_1", "pc_10")),
                   list(first = fit_first, second = fit_second, both = fit_both, joint = fit_joint,
                        by_hand = fit_by_hand))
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
forked <- with_rinla_fork(function(salm, priors) {
    fixed <- list(prec.intercept = 1e-6, prec = 1e-6)
    bugs <- list(prec = list(prior = "loggamma", param = c(0.001, 0.001)))
    formula <- y ~ ldose + dose1000 + f(rand, model = "iid", hyper = bugs)
    fit_prior <- function(p) {
        inla(y ~ ldose + dose1000 + f(rand, model = "iid", hyper = list(prec = p)), family = "poisson", data = salm,
             control.fixed = fixed)
    }
    fits <- list(bugs = inla(formula, family = "poisson", data = salm, control.fixed = fixed))
    for (k in 2:5) fits[[c("default", "pc_0.1", "pc_1", "pc_10")[k - 1]]] <- fit_prior(priors[[k]])
    fits$first <- inla(formula, family = "poisson", data = salm[salm$second == 0, ], control.fixed = fixed)
    fits$second <- inla(y ~ ldose + dose1000 + f(rand, model = "iid"), family = "poisson",
                        data = salm[salm$second == 1, ], control.fixed = fixed,
                        control.update = list(result = fits$first))
    fits$both <- inla(y ~ second * (ldose + dose1000) + f(rand, model = "iid", hyper = bugs), family = "poisson",
                      data = salm, control.fixed = fixed)
    joint_prior <- inla.jp.define(function(theta, theta.desc = NULL) {
        kappa <- -log(0.01)
        s <- sqrt(exp(-theta[1]) + exp(-theta[2]))
        log(kappa) - kappa * s - theta[1] - theta[2] - log(2) - 3 * log(s)
    })
    fits$joint <- inla(y ~ ldose + dose1000 + f(rand, model = "iid") + f(dose_id, model = "iid"), family = "poisson",
                       data = salm, control.fixed = fixed, control.expert = list(jp = joint_prior))
    pc_by_hand <- inla.jp.define(function(theta, theta.desc = NULL) {
        lambda <- -log(0.01)
        log(lambda / 2) - theta[1] / 2 - lambda * exp(-theta[1] / 2)
    })
    fits$by_hand <- inla(y ~ ldose + dose1000 + f(rand, model = "iid"), family = "poisson", data = salm,
                         control.fixed = fixed, control.expert = list(jp = pc_by_hand))
    list(fits = fits, build = rinla_build())
}, salm = salm, priors = priors)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-0a32e95"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- t(sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
}))
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|         | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:--------|------------------------:|-------------------:|---------------------:|
| bugs    |                 4.3e-07 |            2.1e-07 |              8.0e-07 |
| default |                 6.5e-07 |            3.0e-07 |              6.8e-06 |
| pc_0.1  |                -1.6e-08 |            6.9e-08 |              3.2e-08 |
| pc_1    |                 3.6e-07 |            1.8e-07 |              5.9e-07 |
| pc_10   |                 3.6e-07 |            1.8e-07 |              3.9e-07 |
| first   |                 1.9e-08 |            7.0e-08 |              1.1e-08 |
| second  |                 6.9e-03 |            8.4e-06 |              1.8e-05 |
| both    |                 6.0e-07 |            2.9e-07 |              2.3e-06 |
| joint   |                 1.9e-07 |            7.9e-07 |              1.1e-05 |
| by_hand |                 3.8e-07 |            1.7e-07 |              5.9e-07 |

The differences are tiny but for the marginal likelihood of the updated
fit, 0.0069 above the forked build’s. R-INLA normalises the prior that
`control.update` makes from the first fit wrongly, so that it integrates
to $(\sigma^+ + \sigma^-)\sqrt{\sigma^+\sigma^-}/2$ rather than 1, where
$\sigma^+$ and $\sigma^-$ are the first fit’s corrections of its
standard deviation for skewness; the logarithm of that factor, 0.0069,
is the difference ([R-INLA bug
096](https://github.com/ecorecipes/r-inla/tree/fix/096-control-update-normalisation)).
As refits with the official program plus one fix show, the other
differences come from the fixes of the skewness correction of the
hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
and, in the last digits of the fixed effects, of the units of the
variational Bayes correction of the means (van Niekerk and Rue 2024)
([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)).

## Summary

In this vignette we:

1.  Fitted the Poisson model of the salmonella assay, with an effect of
    each plate, under the priors of the BUGS example.
2.  Refitted it under four other priors of the plates’ precision, and
    compared the posteriors of its standard deviation.
3.  Plotted the priors and posteriors on R-INLA’s internal scale, and
    measured the sensitivity by Hellinger distances.
4.  Updated a fit with new data through `control.update`, and compared
    the result with a joint fit.
5.  Gave two hyperparameters a joint prior with `inla.jp.define`, and
    checked the construction against a built-in prior.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-breslow1984extra" class="csl-entry">

Breslow, N. E. 1984. “Extra-Poisson Variation in Log-Linear Models.”
*Applied Statistics* 33 (1): 38–44. <https://doi.org/10.2307/2347661>.

</div>

<div id="ref-fuglstad2020intuitive" class="csl-entry">

Fuglstad, Geir-Arne, Ingeborg Gullikstad Hem, Alexander Knight, Håvard
Rue, and Andrea Riebler. 2020. “Intuitive Joint Priors for Variance
Parameters.” *Bayesian Analysis* 15 (4): 1109–37.
<https://doi.org/10.1214/19-BA1185>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-goudie2020multibugs" class="csl-entry">

Goudie, Robert J. B., Rebecca M. Turner, Daniela De Angelis, and Andrew
Thomas. 2020. “MultiBUGS: A Parallel Implementation of the BUGS Modeling
Framework for Faster Bayesian Inference.” *Journal of Statistical
Software* 95 (7): 1–20. <https://doi.org/10.18637/jss.v095.i07>.

</div>

<div id="ref-lunn2000winbugs" class="csl-entry">

Lunn, David J., Andrew Thomas, Nicky Best, and David Spiegelhalter.
2000. “WinBUGS - a Bayesian Modelling Framework: Concepts, Structure,
and Extensibility.” *Statistics and Computing* 10 (4): 325–37.
<https://doi.org/10.1023/A:1008929526011>.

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

<div id="ref-roos2011sensitivity" class="csl-entry">

Roos, Małgorzata, and Leonhard Held. 2011. “Sensitivity Analysis in
Bayesian Generalized Linear Mixed Models for Binary Data.” *Bayesian
Analysis* 6 (2): 259–78. <https://doi.org/10.1214/11-BA609>.

</div>

<div id="ref-roos2015sensitivity" class="csl-entry">

Roos, Małgorzata, Thiago G. Martins, Leonhard Held, and Håvard Rue.
2015. “Sensitivity Analysis for Bayesian Hierarchical Models.” *Bayesian
Analysis* 10 (2): 321–49. <https://doi.org/10.1214/14-BA909>.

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

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
