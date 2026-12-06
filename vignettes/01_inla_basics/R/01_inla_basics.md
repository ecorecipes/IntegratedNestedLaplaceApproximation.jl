# Latent Gaussian models and a first INLA fit in R-INLA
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
- [Working with marginals](#working-with-marginals)
- [Priors](#priors)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Bayesian inference for a hierarchical model usually means sampling from
its posterior by Markov chain Monte Carlo. For a large class of models,
the **latent Gaussian models**, **integrated nested Laplace
approximations** (INLA) compute the posterior marginal distributions
directly instead, by Laplace approximations and numerical integration,
accurately and in a fraction of the time (Rue et al. 2009, 2017).

A latent Gaussian model has three stages. The observations $y_i$ depend
on a **latent field** $x$ through a linear predictor $\eta_i$, one of
its elements; the latent field is Gaussian given a few
**hyperparameters** $\theta$; and the hyperparameters have priors:

$$y_i \mid x, \theta \sim \pi(y_i \mid \eta_i, \theta), \qquad
x \mid \theta \sim N\left(0, Q(\theta)^{-1}\right), \qquad
\theta \sim \pi(\theta).$$

The latent field holds the linear predictor, the intercept and the fixed
and random effects. Its precision matrix $Q(\theta)$ is sparse, which
makes $x$ a Gaussian Markov random field (Rue and Held 2005).
Generalised linear (mixed) models, smoothing splines, time series and
spatial models all take this form.

INLA approximates the posterior marginals in three steps (Rue et al.
2009; van Niekerk et al. 2023):

1.  For each $\theta$, a Gaussian approximation
    $\tilde\pi_G(x \mid \theta, y)$ at the mode $x^*(\theta)$ of
    $\pi(x \mid \theta, y)$ gives the Laplace approximation (Tierney and
    Kadane 1986) of the posterior of the hyperparameters,
    $$\tilde\pi(\theta \mid y) \propto
    \frac{\pi(y \mid x, \theta)\, \pi(x \mid \theta)\, \pi(\theta)}
    {\tilde\pi_G(x \mid \theta, y)} \bigg|_{x = x^*(\theta)} .$$
2.  It finds the mode of $\tilde\pi(\theta \mid y)$ and a set of
    integration points $\theta_k$ around it.
3.  It approximates the marginal of each latent variable given each
    $\theta_k$, a Gaussian whose mean a variational Bayes step corrects
    (van Niekerk et al. 2023), and integrates over the hyperparameters
    numerically:
    $$\tilde\pi(x_i \mid y) = \sum_k \tilde\pi(x_i \mid \theta_k, y)\,
    \tilde\pi(\theta_k \mid y)\, \Delta_k .$$

| Symbol | Meaning |
|:---|:---|
| $y$ | the observations |
| $\eta$ | the linear predictor, linked to the mean of each observation |
| $x$ | the latent Gaussian field: $\eta$, the intercept and the fixed and random effects |
| $\theta$ | the hyperparameters: precisions, correlations and parameters of the likelihood |

This vignette follows the first INLA example of Moraga (2019, ch. 4) and
the introduction to INLA of Gómez-Rubio (2020, ch. 2): a binomial model
of the mortality after cardiac surgery in 12 hospitals, the “Surgical”
example of the BUGS examples (Lunn et al. 2000; Goudie et al. 2020). It
fits the model with R-INLA (Rue et al. 2026; Martins et al. 2013; van
Niekerk et al. 2021), an R (R Core Team 2026) package, and draws the
figures with ggplot2 (Wickham 2016). The [Julia
vignette](../01_inla_basics.qmd) fits the same model with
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

The data give, for each of 12 hospitals that perform cardiac surgery on
babies, the number of operations, `n`, and the number of deaths, `r`
(Lunn et al. 2000). The hospitals are labelled A to L. The **crude
mortality rate** of a hospital is $r_i / n_i$:

``` r
surg <- read.csv("../surg.csv")
surg$rate <- surg$r / surg$n
surg
```

         n  r hospital       rate
    1   47  0        A 0.00000000
    2  148 18        B 0.12162162
    3  119  8        C 0.06722689
    4  810 46        D 0.05679012
    5  211  8        E 0.03791469
    6  196 13        F 0.06632653
    7  148  9        G 0.06081081
    8  215 31        H 0.14418605
    9  207 14        I 0.06763285
    10  97  8        J 0.08247423
    11 256 29        K 0.11328125
    12 360 24        L 0.06666667

The crude rates range from 0, at hospital A, to 0.14, at hospital H, and
there were 208 deaths in 2814 operations, 7.4%. Hospital A had only 47
operations, and a rate of 0 there is weak evidence that its risk is
lower than elsewhere.

## The model

The number of deaths in hospital $i$ is binomial, and the log-odds of
death are an intercept plus a random effect of the hospital:

$$r_i \sim \text{Binomial}(n_i, p_i), \qquad
\operatorname{logit}(p_i) = \eta_i = \beta_0 + u_i, \qquad
u_i \mid \tau \sim N(0, \tau^{-1}).$$

The latent field is $x = (\eta_1, \dots, \eta_{12}, \beta_0, u_1, \dots,
u_{12})$, and the only hyperparameter is the precision $\tau$ of the
hospital effects, or their standard deviation $\sigma = \tau^{-1/2}$.
The **random effect** $u_i$ lets the hospitals’ risks differ but shrinks
each towards the typical risk, the more so the fewer operations a
hospital has: the hospitals borrow strength from each other.

The priors are R-INLA’s defaults: a flat prior on the intercept (a
Gaussian of precision 0), and a gamma prior with shape 1 and rate
$5 \times 10^{-5}$ on $\tau$, set as a log-gamma prior on $\log \tau$.
In R-INLA’s formula, `1` is the intercept and
`f(hospital, model = "iid")` the independent (iid) random effect:

``` r
formula <- r ~ 1 + f(hospital, model = "iid")
```

## Fitting the model

`inla()` takes the formula, the data, the likelihood and the numbers of
trials. `control.predictor` asks for the fitted values, and
`control.compute` for their marginals too:

``` r
fit <- inla(formula, family = "binomial", data = surg, Ntrials = n,
            control.predictor = list(compute = TRUE),
            control.compute = list(return.marginals.predictor = TRUE))
summary(fit)
```

    Time used:
        Pre = 0.991, Running = 0.821, Post = 0.0318, Total = 1.84 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -2.535 0.123     -2.796   -2.531     -2.302 -2.532   0

    Random effects:
      Name    Model
        hospital IID model

    Model hyperparameters:
                            mean     sd 0.025quant 0.5quant 0.975quant mode
    Precision for hospital 53.33 123.81       3.00    13.80     193.45 6.75

    Marginal log-Likelihood:  -46.89 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects

``` r
fit$summary.fixed
```

                     mean        sd 0.025quant  0.5quant 0.975quant      mode
    (Intercept) -2.535214 0.1228387   -2.79564 -2.530852  -2.301914 -2.531711
                         kld
    (Intercept) 3.537051e-06

The intercept is the log-odds of death in a typical hospital. Its
posterior marginal, `fit$marginals.fixed[["(Intercept)"]]`, is a table
of points and densities, and `inla.tmarginal()` gives the marginal of a
monotone function of it: here the typical risk of death,
$p_0 = \operatorname{logit}^{-1}(\beta_0)$. `inla.zmarginal()` gives its
mean, standard deviation and quantiles:

``` r
beta0 <- fit$marginals.fixed[["(Intercept)"]]
p0 <- inla.tmarginal(function(b) 1 / (1 + exp(-b)), beta0)
inla.zmarginal(p0)
```

    Mean            0.0738605 
    Stdev           0.00824009 
    Quantile  0.025 0.0576445 
    Quantile  0.25  0.0685702 
    Quantile  0.5   0.0737137 
    Quantile  0.75  0.0789518 
    Quantile  0.975 0.0908339 

### Hyperparameters

``` r
fit$summary.hyperpar
```

                               mean       sd 0.025quant 0.5quant 0.975quant
    Precision for hospital 53.32684 123.8129   3.000677 13.79975   193.4497
                               mode
    Precision for hospital 6.749787

A precision is hard to interpret. The standard deviation of the hospital
effects, $\sigma = \tau^{-1/2}$, is on the scale of the log-odds:

``` r
tau <- fit$marginals.hyperpar[["Precision for hospital"]]
sigma <- inla.tmarginal(function(t) 1 / sqrt(t), tau)
inla.zmarginal(sigma)
```

    Mean            0.276234 
    Stdev           0.132968 
    Quantile  0.025 0.062836 
    Quantile  0.25  0.181527 
    Quantile  0.5   0.26591 
    Quantile  0.75  0.354706 
    Quantile  0.975 0.574224 

### Random effects

The posterior summaries of the hospital effects $u_i$, by hospital:

``` r
fit$summary.random$hospital
```

       ID        mean        sd    0.025quant    0.5quant 0.975quant         mode
    1   A -0.24686353 0.3210933 -1.0210239611 -0.18526224  0.2445004 -0.031964596
    2   B  0.26635757 0.2406261 -0.1164219910  0.23866733  0.7965793  0.055596084
    3   C -0.04070275 0.2254073 -0.5184801625 -0.03109543  0.4106275  0.003618907
    4   D -0.19389985 0.1673740 -0.5454396277 -0.18293701  0.1047493 -0.149388558
    5   E -0.28494512 0.2527927 -0.8483802268 -0.25428688  0.1109652 -0.062363194
    6   F -0.05550211 0.2053706 -0.4894591968 -0.04487677  0.3506857 -0.012067378
    7   G -0.08519171 0.2212725 -0.5647896031 -0.06687975  0.3379595 -0.031883018
    8   H  0.43900922 0.2592367  0.0007827779  0.43251083  0.9686258  0.440239731
    9   I -0.04695752 0.2022796 -0.4714953748 -0.03831085  0.3565630 -0.005957746
    10  J  0.03749076 0.2305029 -0.4199164487  0.02691888  0.5313381 -0.007280457
    11  K  0.27626136 0.2158887 -0.0738678814  0.25752099  0.7419225  0.227445121
    12  L -0.06381157 0.1815081 -0.4427543917 -0.05499351  0.2945839 -0.024577667
                kld
    1  6.061667e-05
    2  5.575038e-06
    3  3.429492e-07
    4  6.540194e-07
    5  6.845090e-06
    6  4.871929e-07
    7  5.838094e-07
    8  5.068227e-05
    9  4.522707e-07
    10 2.345671e-07
    11 3.570103e-06
    12 3.865161e-07

### Fitted values

With the logit link, the fitted values are the risks $p_i$:

``` r
risk <- fit$summary.fitted.values
data.frame(hospital = surg$hospital, crude = surg$rate, mean = risk$mean,
           lower = risk$`0.025quant`, upper = risk$`0.975quant`)
```

       hospital      crude       mean      lower      upper
    1         A 0.00000000 0.06124440 0.02731575 0.09504930
    2         B 0.12162162 0.09531581 0.06546656 0.14235233
    3         C 0.06722689 0.07221813 0.04470858 0.10575647
    4         D 0.05679012 0.06184973 0.04655586 0.07861505
    5         E 0.03791469 0.05796030 0.03288526 0.08352319
    6         F 0.06632653 0.07091445 0.04665700 0.09919240
    7         G 0.06081081 0.06926355 0.04298783 0.09927476
    8         H 0.14418605 0.11119251 0.07270071 0.16123971
    9         I 0.06763285 0.07142263 0.04756505 0.09942300
    10        J 0.08247423 0.07761394 0.04894421 0.11694250
    11        K 0.11328125 0.09573900 0.06866259 0.13382615
    12        L 0.06666667 0.07000929 0.04987211 0.09263296

``` r
risks <- data.frame(hospital = surg$hospital, crude = surg$rate, mean = risk$mean,
                    lower = risk$`0.025quant`, upper = risk$`0.975quant`)
ggplot(risks, aes(hospital)) +
    geom_pointrange(aes(y = mean, ymin = lower, ymax = upper)) +
    geom_point(aes(y = crude), shape = 4, size = 3) +
    labs(x = "hospital", y = "risk of death") +
    theme_minimal()
```

<div id="fig-risk">

![](01_inla_basics_files/figure-commonmark/fig-risk-1.svg)

Figure 1: Crude mortality rates (crosses) and posterior means of the
risks of death with their 95% credible intervals (points and bars), by
hospital.

</div>

The posterior means are pulled from the crude rates towards the typical
risk, most for the hospitals with few operations: hospital A’s mean is
well above its crude rate of 0.

## Working with marginals

R-INLA stores each posterior marginal as a table of points and
densities, and its functions for marginals work on these tables:

| R-INLA | Result |
|:---|:---|
| `inla.dmarginal`, `inla.pmarginal`, `inla.qmarginal` | density, distribution function, quantiles |
| `inla.tmarginal` | the marginal of a monotone transformation |
| `inla.zmarginal` | mean, standard deviation and quantiles |
| `inla.hpdmarginal` | highest posterior density interval |
| `inla.emarginal` | the posterior expectation of a function |

The posterior of $\sigma$ is skewed, so its 95% **highest posterior
density** (HPD) interval, the shortest interval with that probability,
lies to the left of the equal-tailed one:

``` r
list(hpd = inla.hpdmarginal(0.95, sigma), equal_tailed = inla.qmarginal(c(0.025, 0.975), sigma))
```

    $hpd
                      low      high
    level:0.95 0.05218729 0.5115814

    $equal_tailed
    [1] 0.0628360 0.5742238

``` r
grid <- seq(inla.qmarginal(0.001, sigma), inla.qmarginal(0.999, sigma), length.out = 200)
density_sigma <- data.frame(x = grid, y = inla.dmarginal(grid, sigma))
ggplot(density_sigma, aes(x, y)) +
    geom_line(linewidth = 1) +
    geom_vline(xintercept = as.vector(inla.hpdmarginal(0.95, sigma)), linetype = "dashed", colour = "grey") +
    labs(x = expression(sigma), y = "density") +
    theme_minimal()
```

<div id="fig-sigma">

![](01_inla_basics_files/figure-commonmark/fig-sigma-1.svg)

Figure 2: Posterior density of the standard deviation $\sigma$ of the
hospital effects, with its 95% HPD interval (dashed lines).

</div>

`inla.emarginal()` gives the posterior mean of any function of a
parameter. The posterior mean of $\sigma$ differs from
$1/\sqrt{E(\tau \mid y)}$, and that of the variance $\sigma^2 = 1/\tau$
from the square of either:

``` r
c(mean_sigma = inla.emarginal(function(s) s, sigma),
  one_over_sqrt_mean_tau = 1 / sqrt(inla.emarginal(function(t) t, tau)),
  mean_sigma2 = inla.emarginal(function(t) 1 / t, tau))
```

                mean_sigma one_over_sqrt_mean_tau            mean_sigma2 
                0.27623431             0.16647782             0.09417906 

The distribution functions of the fitted values give the probability
that a hospital’s risk of death exceeds a threshold, here 10%:

``` r
data.frame(hospital = surg$hospital, crude = surg$rate,
           prob_above_10pc = sapply(fit$marginals.fitted.values, function(m) 1 - inla.pmarginal(0.1, m)))
```

                        hospital      crude prob_above_10pc
    fitted.Predictor.01        A 0.00000000    1.479546e-02
    fitted.Predictor.02        B 0.12162162    3.539141e-01
    fitted.Predictor.03        C 0.06722689    4.303685e-02
    fitted.Predictor.04        D 0.05679012    3.266339e-06
    fitted.Predictor.05        E 0.03791469    1.112589e-03
    fitted.Predictor.06        F 0.06632653    2.246946e-02
    fitted.Predictor.07        G 0.06081081    2.284132e-02
    fitted.Predictor.08        H 0.14418605    6.553475e-01
    fitted.Predictor.09        I 0.06763285    2.309184e-02
    fitted.Predictor.10        J 0.08247423    9.266599e-02
    fitted.Predictor.11        K 0.11328125    3.654266e-01
    fitted.Predictor.12        L 0.06666667    7.065512e-03

Hospital H’s risk is more likely than not to exceed 10%, and those of B
and K have about one chance in three; for the others the probability is
below 0.1.

## Priors

`inla.priors.used()` lists the priors of the fit: those of the
hyperparameters, on their internal scale ($\log \tau$ here), and those
of the fixed effects:

``` r
inla.priors.used(fit)
```

    section=[family]
        tag=[INLA.Data1] component=[binomial]
    section=[fixed]
        tag=[(Intercept)] component=[(Intercept)]
            beta:
                parameter=[(Intercept)]
                prior=[normal]
                param=[0, 0]
    section=[random]
        tag=[hospital] component=[hospital]
            theta1:
                parameter=[log precision]
                prior=[loggamma]
                param=[1e+00, 5e-05]
            group.theta1:
                parameter=[logit correlation]
                prior=[normal]
                param=[0.0, 0.2]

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
write_rinla_results(list(surgical = fit), "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(surg) {
    fit <- inla(r ~ 1 + f(hospital, model = "iid"), family = "binomial", data = surg, Ntrials = n,
                control.predictor = list(compute = TRUE))
    list(fits = list(surgical = fit), build = rinla_build())
}, surg = surg)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-0a32e95"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and in the posterior means and standard deviations of the fixed effect,
the hyperparameter and the fitted values, the last three in units of the
forked build’s posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
b <- forked$fits$surgical
differences <- c("log marginal likelihood" = unname(fit$mlik[1, 1] - b$mlik[1, 1]),
                 "fixed effect (sd)" = largest(fit$summary.fixed, b$summary.fixed),
                 "hyperparameter (sd)" = largest(fit$summary.hyperpar, b$summary.hyperpar),
                 "fitted values (sd)" = largest(fit$summary.fitted.values, b$summary.fitted.values))
knitr::kable(data.frame(difference = sprintf("%.1e", differences), row.names = names(differences)),
             align = "r")
```

|                         | difference |
|:------------------------|-----------:|
| log marginal likelihood |   -1.7e-08 |
| fixed effect (sd)       |    5.7e-09 |
| hyperparameter (sd)     |    1.4e-07 |
| fitted values (sd)      |    1.8e-08 |

The two builds agree to within $1.4 \times 10^{-7}$ posterior standard
deviations, in the last digits. Fits with the official program plus a
single fix show which fixes explain the differences:

- the fix of the skewness correction of the hyperparameters’ standard
  deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
  moves the summaries of the precision and of the fitted values, and the
  log marginal likelihood;
- the fix of the units of the variational Bayes correction of the means
  (van Niekerk and Rue 2024) ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
  moves the intercept, by about $5 \times 10^{-9}$ posterior standard
  deviations.

## Summary

In this vignette we:

1.  Wrote a binomial model of the mortality in 12 hospitals as a latent
    Gaussian model, with an iid random effect of the hospital.
2.  Fitted it with `inla()`, and read the summaries of the fixed effect,
    the hyperparameter, the random effects and the fitted values.
3.  Transformed marginals with `inla.tmarginal()`: the intercept to the
    typical risk, the precision to a standard deviation.
4.  Summarised marginals with `inla.zmarginal()`, `inla.hpdmarginal()`,
    `inla.emarginal()` and `inla.pmarginal()`, and found the hospitals
    whose risk of death is likely to exceed 10%.
5.  Listed the priors of the fit with `inla.priors.used()`.
6.  Refitted the model with the forked build of R-INLA, and compared the
    two builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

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

<div id="ref-martins2013bayesian" class="csl-entry">

Martins, Thiago G., Daniel Simpson, Finn Lindgren, and Håvard Rue. 2013.
“Bayesian Computing with INLA: New Features.” *Computational Statistics
& Data Analysis* 67: 68–83.
<https://doi.org/10.1016/j.csda.2013.04.014>.

</div>

<div id="ref-moraga2019geospatial" class="csl-entry">

Moraga, Paula. 2019. *Geospatial Health Data: Modeling and Visualization
with R-INLA and Shiny*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429341823>.

</div>

<div id="ref-vanniekerk2021new" class="csl-entry">

Niekerk, Janet van, Haakon Bakka, Håvard Rue, and Olaf Schenk. 2021.
“New Frontiers in Bayesian Modeling Using the INLA Package in R.”
*Journal of Statistical Software* 100 (2): 1–28.
<https://doi.org/10.18637/jss.v100.i02>.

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

<div id="ref-rue2005gaussian" class="csl-entry">

Rue, Havard, and Leonhard Held. 2005. *Gaussian Markov Random Fields*.
Chapman & Hall/CRC. <https://doi.org/10.1201/9780203492024>.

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

<div id="ref-tierney1986accurate" class="csl-entry">

Tierney, Luke, and Joseph B. Kadane. 1986. “Accurate Approximations for
Posterior Moments and Marginal Densities.” *Journal of the American
Statistical Association* 81 (393): 82–86.
<https://doi.org/10.1080/01621459.1986.10478240>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
