# Choosing priors in R-INLA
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
- [The priors used](#the-priors-used)
- [Two modes](#two-modes)
- [Informative priors](#informative-priors)
- [Penalised complexity priors](#penalised-complexity-priors)
- [Priors of your own](#priors-of-your-own)
- [The posterior under each prior](#the-posterior-under-each-prior)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A Bayesian model needs a prior for every parameter. In INLA the fixed
effects have Gaussian priors, and each hyperparameter has a prior on its
**internal scale**, the scale on which INLA explores it: a precision
$\tau$ is explored as $\theta = \log \tau$, so its prior is a density of
$\log \tau$ (Gómez-Rubio 2020, ch. 5). A prior on another scale, such as
the standard deviation $\sigma = \tau^{-1/2}$, becomes a prior on
$\theta$ through the change of variables

$$\pi_\theta(\theta) = \pi_\sigma(\sigma) \left| \frac{d\sigma}{d\theta} \right|
= \pi_\sigma(e^{-\theta/2}) \, \frac{e^{-\theta/2}}{2} .$$

R-INLA’s default prior on a precision is a gamma with shape 1 and rate
$5 \times 10^{-5}$ (a log-gamma prior on $\theta$). It looks vague, but
the variance of a random effect with few levels is poorly determined by
the data, and its posterior then depends on the prior (Gelman 2006).
This vignette compares the posterior of such a variance under several
priors:

| Prior | R-INLA |
|:---|:---|
| log-gamma | `list(prior = "loggamma", param = c(a, b))` |
| Gaussian on $\log \tau$ | `list(prior = "gaussian", param = c(mean, precision))` |
| penalised complexity (PC) | `list(prior = "pc.prec", param = c(u, alpha))` |
| half-Cauchy on $\sigma$ | an `expression:` or `table:` prior |
| uniform on $\sigma$ | an `expression:` prior |

The example is the nitrogen content of reeds at three sites, from the
mixed models chapter of Wang et al. (2018, ch. 5). The vignette follows
Faraway (2020) on the same data, Gómez-Rubio (2020, secs. 5.2–5.4),
Bakka (2021) on PC priors, and Krainski et al. (2019, sec. 1.6.5). It
fits the models with integrated nested Laplace approximations (INLA, Rue
et al. 2009) in R-INLA (Rue et al. 2026), an R (R Core Team 2026)
package, and draws the figures with ggplot2 (Wickham 2016). The [Julia
vignette](../06_priors.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl (Frost 2026) in Julia (Bezanson
et al. 2017).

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

The data come from the book’s R package (Faraway et al. 2023), whose
licence does not allow them to be redistributed here: `../data.R`
downloads them from the book’s repository, at a fixed commit, makes the
data frame used here, and writes it to the CSV file that the Julia
vignette reads (see the [README](../README.md)). Five reeds were sampled
at each of three sites, and their nitrogen content (%) measured:

``` r
source("../data.R", chdir = TRUE)
aggregate(nitrogen ~ site, reeds, function(x) c(n = length(x), mean = mean(x), sd = sd(x)))
```

      site nitrogen.n nitrogen.mean nitrogen.sd
    1    A  5.0000000     2.9940000   0.2697777
    2    B  5.0000000     2.5960000   0.2779029
    3    C  5.0000000     3.4980000   0.3262974

## The model

The sites are a sample of the sites that could have been chosen, so they
have a random effect:

$$y_{ij} = \mu + u_i + \epsilon_{ij}, \qquad
u_i \sim N(0, \sigma_u^2), \qquad \epsilon_{ij} \sim N(0, \sigma^2),$$

for reed $j$ at site $i$. The model has two hyperparameters, the
precisions $\tau_u = \sigma_u^{-2}$ of the site effects and
$\tau = \sigma^{-2}$ of the errors, both with the default prior here:

``` r
formula <- nitrogen ~ 1 + f(site, model = "iid")
```

## Fitting the model

``` r
fit <- inla(formula, data = reeds, control.predictor = list(compute = TRUE))
summary(fit)
```

    Time used:
        Pre = 1.31, Running = 0.665, Post = 0.0428, Total = 2.02 
    Fixed effects:
                 mean    sd 0.025quant 0.5quant 0.975quant  mode   kld
    (Intercept) 3.029 0.201       2.62    3.029      3.439 3.029 0.002

    Random effects:
      Name    Model
        site IID model

    Model hyperparameters:
                                             mean    sd 0.025quant 0.5quant
    Precision for the Gaussian observations 13.56  5.39       5.65    12.69
    Precision for site                      18.12 18.82       2.27    12.57
                                            0.975quant  mode
    Precision for the Gaussian observations      26.50 11.07
    Precision for site                           67.73  5.95

    Marginal log-Likelihood:  -20.88 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects

``` r
fit$summary.fixed
```

                    mean        sd 0.025quant 0.5quant 0.975quant     mode
    (Intercept) 3.029333 0.2012181   2.619837 3.029333   3.438829 3.029333
                        kld
    (Intercept) 0.002401755

### Hyperparameters

``` r
fit$summary.hyperpar
```

                                                mean       sd 0.025quant 0.5quant
    Precision for the Gaussian observations 13.56495  5.38645   5.653644 12.68989
    Precision for site                      18.12474 18.81840   2.273149 12.56716
                                            0.975quant      mode
    Precision for the Gaussian observations   26.49796 11.069996
    Precision for site                        67.73402  5.953826

### Random effects

``` r
fit$summary.random$site
```

      ID        mean        sd  0.025quant    0.5quant 0.975quant        mode
    1  A -0.02407551 0.2041083 -0.45438507 -0.01894892 0.39246427 -0.01948694
    2  B -0.29553298 0.2394188 -0.81300236 -0.27833279 0.08312046 -0.29242544
    3  C  0.31960718 0.2449231 -0.06698183  0.30474097 0.84543364  0.31868614
               kld
    1 0.0022402835
    2 0.0008030321
    3 0.0006823130

### Fitted values

The fitted value of each reed is its site’s mean, shrunk towards the
overall mean:

``` r
head(fit$summary.fitted.values, 3)
```

                            mean        sd 0.025quant 0.5quant 0.975quant     mode
    fitted.Predictor.01 3.005177 0.1208757   2.766589 3.004974   3.244907 3.004542
    fitted.Predictor.02 3.005177 0.1208757   2.766589 3.004974   3.244907 3.004542
    fitted.Predictor.03 3.005177 0.1208757   2.766589 3.004974   3.244907 3.004542

## The priors used

`inla.priors.used()` lists the priors of a fit:

``` r
inla.priors.used(fit)
```

    section=[family]
        tag=[INLA.Data1] component=[gaussian]
            theta1:
                parameter=[log precision]
                prior=[loggamma]
                param=[1e+00, 5e-05]
    section=[fixed]
        tag=[(Intercept)] component=[(Intercept)]
            beta:
                parameter=[(Intercept)]
                prior=[normal]
                param=[0, 0]
    section=[random]
        tag=[site] component=[site]
            theta1:
                parameter=[log precision]
                prior=[loggamma]
                param=[1e+00, 5e-05]
            group.theta1:
                parameter=[logit correlation]
                prior=[normal]
                param=[0.0, 0.2]

The posterior of a standard deviation is that of the internal value,
$\theta = \log \tau$, transformed by $\sigma = e^{-\theta/2}$, which is
more robust than transforming the marginal of $\tau$ when the posterior
puts mass near $\tau = 0$:

``` r
sd_marginal <- function(f) inla.tmarginal(function(theta) exp(-theta / 2),
                                          f$internal.marginals.hyperpar[["Log precision for site"]])
summarise <- function(m) unlist(inla.zmarginal(m, silent = TRUE))[c("mean", "sd", "quant0.025", "quant0.5",
                                                                    "quant0.975")]
summarise(sd_marginal(fit))
```

          mean         sd quant0.025   quant0.5 quant0.975 
     0.3097256  0.1387995  0.1220936  0.2817080  0.6579426 

## Two modes

The default prior is far from vague on the scale of $\log \tau_u$: its
density there grows like $\tau_u$ up to $\tau_u = 20{,}000$, where the
site effects all but vanish. With only three sites the data do not rule
that out, and the posterior of $\log \tau_u$ has a second mode, near 10.
INLA explores the posterior around the mode that its optimiser finds,
from an initial value of 4 for a log precision. Started at 10, it finds
the other mode:

``` r
fit_10 <- inla(nitrogen ~ 1 + f(site, model = "iid", hyper = list(prec = list(initial = 10))), data = reeds)
data.frame(start = c(4, 10), mlik = c(fit$mlik[1, 1], fit_10$mlik[1, 1]),
           sd_median = c(summarise(sd_marginal(fit))[["quant0.5"]], summarise(sd_marginal(fit_10))[["quant0.5"]]))
```

      start      mlik   sd_median
    1     4 -21.04888 0.281708013
    2    10 -19.47450 0.008270761

At the second mode the standard deviation of the site effects is about
0.008, and the log marginal likelihood is higher by about 1.6: that mode
holds most of the posterior mass, several times as much as the first.
Neither fit is the whole posterior, and with three sites it is the
default prior, not the data, that decides whether the sites differ at
all. The priors below have no second mode: their densities of
$\log \tau_u$ fall away at large values.

## Informative priors

An informative prior carries knowledge from outside the data. Suppose
that earlier surveys put the standard deviation of the site effects
between about 0.1 and 0.7. A gamma prior with shape 2 and rate 0.1 on
$\tau_u$, of mean 20, says about that: its central 95% interval for
$\tau_u$, from 2.4 to 56, is one from 0.13 to 0.65 for $\sigma_u$. It is
given as R-INLA’s log-gamma prior on $\log \tau_u$. A Gaussian prior on
$\log \tau_u$ is another informative choice; here one with mean
$\log 20$ and precision 1:

``` r
prior <- function(prior, param) list(prec = list(prior = prior, param = param))
fit_loggamma <- inla(nitrogen ~ 1 + f(site, model = "iid", hyper = prior("loggamma", c(2, 0.1))), data = reeds)
fit_gaussian <- inla(nitrogen ~ 1 + f(site, model = "iid", hyper = prior("gaussian", c(log(20), 1))), data = reeds)
rbind("log-gamma(2, 0.1)" = summarise(sd_marginal(fit_loggamma)),
      "Gaussian on the log precision" = summarise(sd_marginal(fit_gaussian)))
```

                                       mean        sd quant0.025  quant0.5
    log-gamma(2, 0.1)             0.3252664 0.1084498  0.1688443 0.3057490
    Gaussian on the log precision 0.3381165 0.1156874  0.1679927 0.3187067
                                  quant0.975
    log-gamma(2, 0.1)              0.5903903
    Gaussian on the log precision  0.6178802

Both informative priors narrow the posterior of $\sigma_u$, to 95%
credible intervals of about 0.17 to 0.6, against 0.12 to 0.66 at the
first mode under the default prior.

## Penalised complexity priors

A penalised complexity (PC) prior shrinks a model component towards a
simpler base model, here no site effect, $\sigma_u = 0$ (Simpson et al.
2017; Bakka 2021). It puts an exponential prior on the distance from the
base model, which for a precision is an exponential prior on $\sigma_u$,
and its one parameter is set by a statement about the scale:
$P(\sigma_u > u) = \alpha$. Following Wang et al. (2018), $u$ is three
times the standard deviation of the data, and $\alpha = 0.01$:

``` r
u <- 3 * sd(reeds$nitrogen)
fit_pc <- inla(nitrogen ~ 1 + f(site, model = "iid", hyper = prior("pc.prec", c(u, 0.01))), data = reeds)
summarise(sd_marginal(fit_pc))
```

          mean         sd quant0.025   quant0.5 quant0.975 
     0.4611793  0.2156448  0.1806413  0.4139482  1.0110291 

`inla.pc.dprec()`, `inla.pc.pprec()`, `inla.pc.qprec()` and
`inla.pc.rprec()` give the PC prior as a distribution of the precision.
The probability that $\sigma_u > u$, that $\tau_u < u^{-2}$, is
$\alpha$:

``` r
inla.pc.pprec(1 / u^2, u, 0.01)
```

    [1] 0.01

Under the PC prior the posterior of $\sigma_u$ is wider, with a median
of 0.41 and a 95% credible interval from 0.18 to 1.0: the prior shrinks
towards no site effect, but leaves standard deviations up to about
$u = 1.4$ plausible.

## Priors of your own

A prior of one’s own is a log density of the internal value $\theta$.
R-INLA reads it as an `expression:`, a formula in the syntax of the
muparser library in which `theta` is the internal value, or as a
`table:` of values, through which it interpolates. The half-Cauchy prior
on a standard deviation, with scale $\lambda$, is a common weakly
informative choice (Gelman 2006):

$$\pi_\sigma(\sigma) = \frac{2}{\pi \lambda \left(1 + (\sigma/\lambda)^2\right)},
\qquad \sigma > 0 .$$

With $\lambda = u / \tan(0.99\,\pi/2)$ it also puts probability 0.01 on
$\sigma_u > u$ (Faraway 2020). Its log density of $\theta$, with the
change of variables above, as an expression:

``` r
lambda <- u / tan(0.99 * pi / 2)
half_cauchy <- sprintf("expression:
    lambda = %.17g;
    sigma = exp(-theta / 2);
    logdens = log(2 / (pi * lambda)) - log(1 + (sigma / lambda)^2);
    return(logdens - theta / 2 - log(2));", lambda)
fit_cauchy <- inla(nitrogen ~ 1 + f(site, model = "iid", hyper = list(prec = list(prior = half_cauchy))),
                   data = reeds)
summarise(sd_marginal(fit_cauchy))
```

          mean         sd quant0.025   quant0.5 quant0.975 
     0.4077575  0.2046572  0.1522331  0.3597808  0.9371650 

The same prior as a table, on a grid of $\theta$, gives the same
posterior:

``` r
log_half_cauchy <- function(theta) {
    sigma <- exp(-theta / 2)
    log(2 / (pi * lambda)) - log1p((sigma / lambda)^2) - theta / 2 - log(2)
}
theta <- seq(-15, 25, by = 0.05)
table_prior <- paste("table:", paste(c(theta, log_half_cauchy(theta)), collapse = " "))
fit_table <- inla(nitrogen ~ 1 + f(site, model = "iid", hyper = list(prec = list(prior = table_prior))),
                  data = reeds)
summarise(sd_marginal(fit_table))
```

          mean         sd quant0.025   quant0.5 quant0.975 
     0.4077448  0.2046573  0.1522794  0.3597477  0.9371969 

An improper uniform prior on $\sigma_u$, $\log \pi_\theta(\theta) =
-\theta/2$ up to a constant, is an expression too (Gelman 2006):

``` r
uniform <- "expression: logdens = -theta / 2; return(logdens);"
fit_uniform <- inla(nitrogen ~ 1 + f(site, model = "iid", hyper = list(prec = list(prior = uniform))),
                    data = reeds)
summarise(sd_marginal(fit_uniform))
```

          mean         sd quant0.025   quant0.5 quant0.975 
     1.2309844  1.2650727  0.2300020  0.8275285  4.6653295 

## The posterior under each prior

``` r
fits <- list("default log-gamma, from 4" = fit, "default log-gamma, from 10" = fit_10,
             "informative log-gamma" = fit_loggamma, "Gaussian" = fit_gaussian, "PC" = fit_pc,
             "half-Cauchy" = fit_cauchy, "uniform" = fit_uniform)
t(sapply(fits, function(f) summarise(sd_marginal(f))))
```

                                      mean          sd  quant0.025    quant0.5
    default log-gamma, from 4  0.309725574 0.138799453 0.122093554 0.281708013
    default log-gamma, from 10 0.009959828 0.006052104 0.003423511 0.008270761
    informative log-gamma      0.325266446 0.108449788 0.168844272 0.305749022
    Gaussian                   0.338116532 0.115687362 0.167992740 0.318706716
    PC                         0.461179295 0.215644784 0.180641346 0.413948180
    half-Cauchy                0.407757467 0.204657240 0.152233105 0.359780787
    uniform                    1.230984387 1.265072708 0.230001951 0.827528534
                               quant0.975
    default log-gamma, from 4  0.65794263
    default log-gamma, from 10 0.02620409
    informative log-gamma      0.59039028
    Gaussian                   0.61788017
    PC                         1.01102913
    half-Cauchy                0.93716499
    uniform                    4.66532955

``` r
s <- seq(0.001, 2, length.out = 400)
densities <- do.call(rbind, lapply(names(fits)[c(3, 5, 6, 7)], function(p)
    data.frame(prior = p, sigma = s, density = inla.dmarginal(s, sd_marginal(fits[[p]])))))
densities$prior <- factor(densities$prior, levels = unique(densities$prior))
ggplot(densities, aes(sigma, density, colour = prior)) +
    geom_line() +
    labs(x = "standard deviation of the site effects", y = "density", colour = "prior") +
    theme_minimal()
```

<div id="fig-sigma">

![](06_priors_files/figure-commonmark/fig-sigma-1.svg)

Figure 1: Posterior densities of the standard deviation $\sigma_u$ of
the site effects under four of the priors.

</div>

With three sites, the posterior of $\sigma_u$ depends on the prior.
Under the default prior it has two modes, near 0.3 and 0.008. The
informative priors give medians near 0.3 and the narrowest intervals;
the PC and half-Cauchy priors, which allow larger values, medians near
0.4 and similar posteriors, as Faraway (2020) found; and the improper
uniform prior a posterior with a long right tail, with a median of 0.83
and a 97.5% quantile of 4.7, as Gelman (2006) found of a uniform prior
with three groups.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the models with the forked
build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variables `INLA_FORK_LIB` and `INLA_FORK_CALL` (see the
vignettes’ README), and writes the summaries of both builds’ fits for
the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(default = fit, default_10 = fit_10, loggamma = fit_loggamma, gaussian = fit_gaussian,
                      pc = fit_pc, half_cauchy = fit_cauchy, table = fit_table, uniform = fit_uniform)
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
forked <- with_rinla_fork(function(reeds, priors) {
    fit_prior <- function(hyper) {
        formula <- if (is.null(hyper)) nitrogen ~ 1 + f(site, model = "iid") else
            nitrogen ~ 1 + f(site, model = "iid", hyper = hyper)
        inla(formula, data = reeds, control.predictor = list(compute = TRUE))
    }
    list(fits = lapply(priors, fit_prior), build = rinla_build())
}, reeds = reeds, priors = list(default = NULL, default_10 = list(prec = list(initial = 10)),
                                loggamma = prior("loggamma", c(2, 0.1)),
                                gaussian = prior("gaussian", c(log(20), 1)), pc = prior("pc.prec", c(u, 0.01)),
                                half_cauchy = list(prec = list(prior = half_cauchy)),
                                table = list(prec = list(prior = table_prior)),
                                uniform = list(prec = list(prior = uniform))))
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
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(abs(differences) >= 1, sprintf("%.0f", differences), sprintf("%.1e", differences)),
             align = "r")
```

|  | default | default_10 | loggamma | gaussian | pc | half_cauchy | table | uniform |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| log marginal likelihood | 1.1e-05 | 2.1e-06 | -4.3e-06 | 2.8e-06 | -3.6e-06 | 1.1e-04 | 3.9e-06 | 5.2e-06 |
| fixed effects (sd) | 4.4e-06 | 8.2e-07 | 1.4e-05 | 6.4e-06 | 1.4e-05 | 2.2e-04 | 4.7e-06 | 3.4e-05 |
| hyperparameters (sd) | 7.0e-05 | 1.5e-05 | 9.2e-06 | 2.8e-05 | 3.6e-05 | 8.3e-04 | 1.6e-05 | 9.7e-05 |

The two builds agree to within $8.3 \times 10^{-4}$ posterior standard
deviations, and their log marginal likelihoods to within
$1.1 \times 10^{-4}$, both under the half-Cauchy prior. Fits with the
official program plus a single fix show which fixes explain the
differences: the fix of the log posterior of the hyperparameters for
all-Gaussian data, which R-INLA took from an expansion of the likelihood
whose terms cancel ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
explains nearly all of them; that of the skewness correction of the
hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
the rest, about $2 \times 10^{-7}$ posterior standard deviations,
through the summaries of the hyperparameters and the log marginal
likelihoods.

## Summary

In this vignette we:

1.  Fitted a Gaussian model with a random effect of the site to the
    nitrogen content of reeds, with R-INLA’s default priors, and listed
    them with `inla.priors.used()`.
2.  Turned the posterior of a precision into that of a standard
    deviation.
3.  Set informative log-gamma and Gaussian priors.
4.  Set a PC prior by a statement $P(\sigma_u > u) = \alpha$, and
    checked it with `inla.pc.pprec()`.
5.  Set a half-Cauchy prior as an expression and as a table, and an
    improper uniform prior on the standard deviation.
6.  Compared the posteriors of the standard deviation of the site
    effects under the six priors, and found two modes under the default
    prior.
7.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bakka2021explanation" class="csl-entry">

Bakka, Haakon. 2021. *An Explanation of PC Priors*. BTopic135.
<https://haakonbakkagit.github.io/btopic135.html>.

</div>

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-faraway2020define" class="csl-entry">

Faraway, Julian. 2020. *Define Your Own Prior with INLA*. Brinla
examples. <https://julianfaraway.github.io/brinla/examples/prior.html>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-gelman2006prior" class="csl-entry">

Gelman, Andrew. 2006. “Prior Distributions for Variance Parameters in
Hierarchical Models (Comment on Article by Browne and Draper).”
*Bayesian Analysis* 1 (3): 515–34. <https://doi.org/10.1214/06-BA117A>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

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

</div>
