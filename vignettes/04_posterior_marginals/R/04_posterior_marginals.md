# Posterior marginals, transformations and posterior sampling in R-INLA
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
- [Marginals as distributions](#marginals-as-distributions)
- [Transformed marginals](#transformed-marginals)
- [Joint posterior samples](#joint-posterior-samples)
- [Samples of the hyperparameters](#samples-of-the-hyperparameters)
- [Joint marginals](#joint-marginals)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

INLA’s main output is the posterior marginal distribution of each
parameter. A marginal answers questions about one parameter at a time:
its mean, its quantiles, the probability that it is negative. Questions
about several parameters at once, such as the effect of a treatment that
depends on a covariate, need their joint posterior. INLA gives it in two
ways: joint samples from the approximation to the posterior, and an
approximation of the joint distribution of a few chosen parameters (Rue
et al. 2009; Chiuchiolo et al. 2023).

This vignette shows both, with a Poisson model of the numbers of
epileptic seizures in a clinical trial (Thall and Vail 1990). Patient
$j$ has $y_{jk}$ seizures in the two weeks before visit $k$, with a
patient effect $b_j$ and an observation effect $e_{jk}$ for the
overdispersion:

$$y_{jk} \sim \text{Poisson}(\mu_{jk}), \qquad
\log \mu_{jk} = \beta_0 + \beta_1 B_j + \beta_2 T_j + \beta_3 (TB)_j
+ \beta_4 A_j + \beta_5 V_k + b_j + e_{jk},$$

with $b_j \sim N(0, \sigma_b^2)$ and $e_{jk} \sim N(0, \sigma_e^2)$.

| Term | Meaning |
|:---|:---|
| $B_j$ | the log of a quarter of the patient’s baseline count, centred |
| $T_j$, $(TB)_j$ | the treatment, and its product with $B_j$, centred |
| $A_j$, $V_k$ | the log of the patient’s age, and an indicator of the fourth visit, centred |
| $\sigma_b$, $\sigma_e$ | standard deviations of the patient and observation effects |

The vignette follows the sections on marginals and sampling of
Gómez-Rubio (2020, secs. 2.6–2.7) and Krainski et al. (2019, sec. 1.5),
and R-INLA’s vignettes on functions of posterior samples (Rue 2023) and
on joint marginals (Chiuchiolo and Rue 2023). The model is the BUGS
examples’ “Epil” (Lunn et al. 2000), which Breslow and Clayton (1993)
also fitted. It is fitted with R-INLA (Rue et al. 2026), an R (R Core
Team 2026) package, and the figures are drawn with ggplot2 (Wickham
2016). The [Julia vignette](../04_posterior_marginals.qmd) fits the same
model with IntegratedNestedLaplaceApproximation.jl (Frost 2026) in Julia
(Bezanson et al. 2017).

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

The data have a row for each of the 59 patients at each of 4 visits: the
number of seizures `y`, the treatment `Trt` (progabide, 1, or placebo,
0), the patient’s seizure count in the 8 weeks before the trial `Base`,
the patient’s age `Age`, the indicator `V4` of the fourth visit, the
patient `Ind` and the observation `rand`. The centred covariates of the
model are those of R-INLA’s version of the example: `ClBase4` is
$\log(\text{Base}/4)$ centred, `CTrt` the treatment centred, `CBT` their
product centred, `ClAge` the log of the age centred and `CV4` the fourth
visit centred:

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

## The model

Both random effects are iid, with penalised complexity priors on their
standard deviations, $P(\sigma > 1) = 0.01$ (Simpson et al. 2017). The
fixed effects have vague Gaussian priors:

``` r
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
formula <- y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, model = "iid", hyper = pc) +
    f(rand, model = "iid", hyper = pc)
```

## Fitting the model

`control.compute = list(config = TRUE)` keeps what
`inla.posterior.sample()` needs, and `selection` asks for the joint
approximation of the treatment’s two coefficients, $\beta_2$ and
$\beta_3$, used below:

``` r
fit <- inla(formula, family = "poisson", data = epil,
            control.predictor = list(compute = TRUE),
            control.compute = list(config = TRUE),
            selection = list(CTrt = 1, CBT = 1))
summary(fit)
```

    Time used:
        Pre = 1.3, Running = 1.53, Post = 0.14, Total = 2.98 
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

    Marginal log-Likelihood:  -658.33 
     is computed 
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

The baseline count raises the rate of seizures strongly ($\beta_1$). The
treatment’s coefficient $\beta_2$ is negative, and its 95% credible
interval just excludes 0.

### Hyperparameters

``` r
fit$summary.hyperpar
```

                           mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for Ind  4.492082 1.244701   2.551704 4.323298   7.412555 4.000522
    Precision for rand 8.202809 1.979674   5.015956 7.965824  12.762829 7.504209

### Random effects

The first patients’ effects $b_j$:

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

The fitted values are the expected numbers of seizures $\mu_{jk}$ of the
first patient at its four visits:

``` r
head(fit$summary.fitted.values, 4)
```

                             mean       sd 0.025quant 0.5quant 0.975quant     mode
    fitted.Predictor.001 4.186811 1.477874   2.021529 3.946717   7.735234 3.510747
    fitted.Predictor.002 3.535197 1.292999   1.654034 3.321363   6.649104 2.934955
    fitted.Predictor.003 3.535197 1.292999   1.654034 3.321363   6.649104 2.934955
    fitted.Predictor.004 3.270946 1.223947   1.505418 3.064091   6.229696 2.692237

## Marginals as distributions

R-INLA stores each posterior marginal as a table of points and
densities, here that of $\beta_2$, and its functions treat the table as
a distribution:

| R-INLA           | Result                        |
|:-----------------|:------------------------------|
| `inla.dmarginal` | the density                   |
| `inla.pmarginal` | the distribution function     |
| `inla.qmarginal` | quantiles                     |
| `inla.rmarginal` | random draws                  |
| `inla.smarginal` | a smoothed table for plotting |

``` r
beta2 <- fit$marginals.fixed$CTrt
list(density_at_0 = inla.dmarginal(0, beta2), prob_negative = inla.pmarginal(0, beta2),
     quartiles = inla.qmarginal(c(0.25, 0.5, 0.75), beta2))
```

    $density_at_0
    [1] 0.2296967

    $prob_negative
    [1] 0.9860695

    $quartiles
    [1] -0.4368722 -0.3348785 -0.2333885

The probability that $\beta_2 < 0$, that the treatment reduces the rate
of seizures of a patient with the average (log) baseline count, is about
0.99. Draws from the marginal follow its density:

``` r
set.seed(1)
draws <- data.frame(x = inla.rmarginal(10000, beta2))
grid <- seq(inla.qmarginal(0.0005, beta2), inla.qmarginal(0.9995, beta2), length.out = 200)
ggplot(draws, aes(x)) +
    geom_histogram(aes(y = after_stat(density)), bins = 60, alpha = 0.3) +
    geom_line(data = data.frame(x = grid, y = inla.dmarginal(grid, beta2)), aes(x, y), linewidth = 1) +
    labs(x = expression(beta[2]), y = "density") +
    theme_minimal()
```

<div id="fig-beta2">

![](04_posterior_marginals_files/figure-commonmark/fig-beta2-1.svg)

Figure 1: Posterior marginal of the treatment coefficient $\beta_2$,
with a histogram of 10000 draws from it.

</div>

## Transformed marginals

`inla.tmarginal()` gives the marginal of a monotone function. The rate
ratio of the treatment, for a patient with the average baseline count,
is $\exp(\beta_2)$; the standard deviations of the random effects are
$\tau^{-1/2}$:

``` r
rate_ratio <- inla.tmarginal(exp, beta2)
sigma_b <- inla.tmarginal(function(t) 1 / sqrt(t), fit$marginals.hyperpar[["Precision for Ind"]])
sigma_e <- inla.tmarginal(function(t) 1 / sqrt(t), fit$marginals.hyperpar[["Precision for rand"]])
t(sapply(list(rate_ratio = rate_ratio, sigma_b = sigma_b, sigma_e = sigma_e),
         function(m) unlist(inla.zmarginal(m, silent = TRUE))))
```

                    mean         sd quant0.025 quant0.25  quant0.5 quant0.75
    rate_ratio 0.7235125 0.11001914  0.5296477 0.6461568 0.7154763 0.7918315
    sigma_b    0.4849457 0.06539932  0.3680721 0.4387283 0.4809143 0.5265686
    sigma_e    0.3565780 0.04209512  0.2804327 0.3269410 0.3542855 0.3835990
               quant0.975
    rate_ratio  0.9623898
    sigma_b     0.6245319
    sigma_e     0.4455663

## Joint posterior samples

`inla.posterior.sample()` draws joint samples of the whole latent field
and the hyperparameters from INLA’s approximation of their posterior,
and any function of them has a posterior sample too. The treatment’s
rate ratio depends on the baseline count: for a patient whose centred
log baseline is $c$, it is $\exp(\beta_2 + \beta_3 c)$, since the
product term changes by $c$ when the treatment does. Its posterior needs
the joint posterior of $\beta_2$ and $\beta_3$.
`inla.posterior.sample.eval()` evaluates a function of the effects, by
name, on each sample:

``` r
set.seed(2)
samples <- inla.posterior.sample(4000, fit, seed = 2)
centre <- mean(log(epil$Base / 4))
base <- seq(5, 150, by = 5)
ratio <- inla.posterior.sample.eval(function(...) exp(CTrt + CBT * (log(base / 4) - centre)), samples)
at <- match(c(10, 30, 100), base)
data.frame(baseline = c(10, 30, 100), median = unname(apply(ratio[at, ], 1, median)),
           prob_reduction = unname(rowMeans(ratio[at, ] < 1)))
```

      baseline    median prob_reduction
    1       10 0.5323652        0.99600
    2       30 0.7844560        0.94375
    3      100 1.1955050        0.28750

``` r
bands <- data.frame(base = base, lower = apply(ratio, 1, quantile, 0.025),
                    middle = apply(ratio, 1, median), upper = apply(ratio, 1, quantile, 0.975))
ggplot(bands, aes(base, middle)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.25) +
    geom_line(linewidth = 1) +
    geom_hline(yintercept = 1, linetype = "dashed", colour = "grey") +
    labs(x = "baseline count of seizures (8 weeks)", y = "rate ratio of the treatment") +
    theme_minimal()
```

<div id="fig-ratio">

![](04_posterior_marginals_files/figure-commonmark/fig-ratio-1.svg)

Figure 2: Posterior median and 95% credible interval of the treatment’s
rate ratio against the baseline seizure count, from 4000 joint posterior
samples.

</div>

The treatment probably reduces the rate of seizures of patients with few
seizures at baseline, but its effect on those with many is uncertain:
$\beta_3$, the coefficient of the product, is positive.

## Samples of the hyperparameters

`inla.hyperpar.sample()` draws the hyperparameters alone, from the
approximation to their joint posterior. Their transformations agree with
the transformed marginals above, within Monte Carlo error:

``` r
set.seed(3)
theta <- inla.hyperpar.sample(4000, fit)
sigma_samples <- data.frame(sigma_b = 1 / sqrt(theta[, "Precision for Ind"]),
                            sigma_e = 1 / sqrt(theta[, "Precision for rand"]))
sapply(sigma_samples, function(s) c(mean = mean(s), sd = sd(s), median = median(s)))
```

              sigma_b    sigma_e
    mean   0.48513393 0.35688000
    sd     0.06603675 0.04224277
    median 0.48276119 0.35542415

## Joint marginals

The fit’s `selection` holds the approximation of the joint posterior of
the selected nodes (Chiuchiolo et al. 2023): their means and covariance,
with skew-normal margins. `summary()` gives its summaries, and
`inla.tjmarginal()` the joint marginal of linear combinations, here
$\beta_2 + \beta_3 c$ for a patient with a baseline count of 100:

``` r
summary(fit$selection)
```

    [1] "Joint marginal is computed for: "
                 mean        sd  0.025quant   0.5quant  0.975quant       mode
    CTrt:1 -0.3352423 0.1523573 -0.63555525 -0.3346632 -0.03821801 -0.3335043
    CBT:1   0.3512612 0.2093796 -0.05885719  0.3511687  0.76190464  0.3509893

``` r
c100 <- log(100 / 4) - centre
A <- matrix(c(1, c100), nrow = 1, dimnames = list("combination", NULL))
combination <- inla.tjmarginal(jmarginal = fit, A = A)
summary(combination)
```

    [1] "Joint marginal is computed for: "
                     mean        sd 0.025quant  0.5quant 0.975quant      mode
    combination 0.1746012 0.3286829 -0.4696329 0.1746109  0.8187807 0.1746296

Draws from the joint approximation give any function of the selected
nodes, as `inla.rjmarginal.eval()` evaluates it on each draw. The rate
ratio at a baseline count of 100 agrees with the joint posterior samples
above:

``` r
draws <- inla.rjmarginal(4000, fit)
ratio_100 <- inla.rjmarginal.eval(function(...) exp(CTrt + CBT * c100), draws)
c(joint_marginal = median(ratio_100), posterior_samples = median(ratio[match(100, base), ]))
```

       joint_marginal posterior_samples 
             1.198490          1.195505 

## Official and forked R-INLA

The fit above uses R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the model with the forked
build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variables `INLA_FORK_LIB` and `INLA_FORK_CALL` (see the
vignettes’ README), and writes the summaries of both builds’ fits for
the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
write_rinla_results(list(epil = fit), "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(epil) {
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    fit <- inla(y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, model = "iid", hyper = pc) +
                    f(rand, model = "iid", hyper = pc),
                family = "poisson", data = epil, control.predictor = list(compute = TRUE),
                control.compute = list(config = TRUE), selection = list(CTrt = 1, CBT = 1))
    list(fits = list(epil = fit), build = rinla_build(),
         selection = as.data.frame(summary(fit$selection)$matrix))
}, epil = epil)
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
deviations of the fixed effects, the hyperparameters, the fitted values
and the joint approximation of the selection, in units of the forked
build’s posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
b <- forked$fits$epil
selection <- as.data.frame(summary(fit$selection)$matrix)
differences <- c("log marginal likelihood" = unname(fit$mlik[1, 1] - b$mlik[1, 1]),
                 "fixed effects (sd)" = largest(fit$summary.fixed, b$summary.fixed),
                 "hyperparameters (sd)" = largest(fit$summary.hyperpar, b$summary.hyperpar),
                 "fitted values (sd)" = largest(fit$summary.fitted.values, b$summary.fitted.values),
                 "selection (sd)" = largest(selection, forked$selection))
knitr::kable(data.frame(difference = sprintf("%.1e", differences), row.names = names(differences)),
             align = "r")
```

|                         | difference |
|:------------------------|-----------:|
| log marginal likelihood |   -1.9e-07 |
| fixed effects (sd)      |    4.0e-07 |
| hyperparameters (sd)    |    7.0e-06 |
| fitted values (sd)      |    6.6e-07 |
| selection (sd)          |    3.9e-07 |

The two builds agree to within $7 \times 10^{-6}$ posterior standard
deviations. Fits with the official program plus a single fix show that
one fix explains all but about $10^{-8}$ of the differences: that of the
skewness correction of the hyperparameters’ standard deviations ([R-INLA
bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which moves the summaries of the hyperparameters and the log marginal
likelihood, and through them those of the fixed effects, the fitted
values and the joint approximation. Posterior samples are not compared:
each build draws its own random numbers, so they differ by Monte Carlo
error.

## Summary

In this vignette we:

1.  Fitted a Poisson model with patient and observation random effects
    to the numbers of seizures in an epilepsy trial.
2.  Used the posterior marginal of the treatment’s coefficient as a
    distribution: its density, distribution function, quantiles and
    draws.
3.  Transformed marginals into a rate ratio and standard deviations.
4.  Drew joint posterior samples, and from them found how the
    treatment’s rate ratio depends on the baseline count of seizures.
5.  Drew samples of the hyperparameters alone.
6.  Approximated the joint posterior of two coefficients, and computed a
    linear combination of them and draws from it.
7.  Refitted the model with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-breslow1993approximate" class="csl-entry">

Breslow, N. E., and D. G. Clayton. 1993. “Approximate Inference in
Generalized Linear Mixed Models.” *Journal of the American Statistical
Association* 88 (421): 9–25.
<https://doi.org/10.1080/01621459.1993.10594284>.

</div>

<div id="ref-chiuchiolo2023joint" class="csl-entry">

Chiuchiolo, Cristian, Janet van Niekerk, and Håvard Rue. 2023. “Joint
Posterior Inference for Latent Gaussian Models with R-INLA.” *Journal of
Statistical Computation and Simulation* 93 (5): 723–52.
<https://doi.org/10.1080/00949655.2022.2117813>.

</div>

<div id="ref-chiuchiolo2023approximating" class="csl-entry">

Chiuchiolo, Cristian, and Håvard Rue. 2023. *Approximating Joint
Marginals*. R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/jmarginal.Rmd>.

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

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

</div>

<div id="ref-lunn2000winbugs" class="csl-entry">

Lunn, David J., Andrew Thomas, Nicky Best, and David Spiegelhalter.
2000. “WinBUGS - a Bayesian Modelling Framework: Concepts, Structure,
and Extensibility.” *Statistics and Computing* 10 (4): 325–37.
<https://doi.org/10.1023/A:1008929526011>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-rue2023inla" class="csl-entry">

Rue, Håvard. 2023. *The Inla.posterior.sample.eval-Function*. R-INLA
vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/sample-eval.Rmd>.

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

<div id="ref-thall1990some" class="csl-entry">

Thall, Peter F., and Stephen C. Vail. 1990. “Some Covariance Models for
Longitudinal Count Data with Overdispersion.” *Biometrics* 46 (3):
657–71. <https://doi.org/10.2307/2532086>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
