# Poisson and binary GLMMs, and replicated AR(1) effects, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [The fleas’ random effects](#the-fleas-random-effects)
  - [Model checking](#model-checking)
- [Overdispersion](#overdispersion)
- [A binary GLMM with AR(1) effects](#a-binary-glmm-with-ar1-effects)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **generalised linear mixed model** (GLMM) adds random effects to the
linear predictor of a generalised linear model, to describe responses
that are counts or binary, and grouped (Fong et al. 2010). For response
$j$ of unit $i$,

$$y_{ij} \sim F(\mu_{ij}), \qquad g(\mu_{ij}) = \eta_{ij} = x_{ij}^\top \beta + u_i,$$

where $F$ is a Poisson or Bernoulli distribution, $g$ its link (log or
logit) and $u_i$ a random effect of unit $i$. An effect for each
observation, $\eta_{ij} = x_{ij}^\top \beta + u_i + \varepsilon_{ij}$,
describes variation beyond the Poisson’s (overdispersion). For a unit
observed repeatedly in time, the random effect can change from one
observation to the next, as a first-order autoregressive (AR(1)) process
of each unit, $u_{it} = \rho\, u_{i,t-1} + e_{it}$.

| Term               | Meaning                                             |
|:-------------------|:----------------------------------------------------|
| $y_{ij}$           | a count or a binary response                        |
| $\beta$            | the fixed effects, on the scale of the link         |
| $u_i$              | the random effect of unit $i$ (a flea, a child)     |
| $\varepsilon_{ij}$ | an observation-level random effect                  |
| $u_{it}$, $\rho$   | an AR(1) process for each unit, and its correlation |

The vignette follows the nitrofen and Ohio examples of Wang et al.
(2018, ch. 5), and of Faraway (2024): the live offspring of water fleas
exposed to a herbicide (Davison and Hinkley 1997), and the wheezing of
children followed from age 7 to 10 (Fitzmaurice and Laird 1993). The
models are fitted with integrated nested Laplace approximations (INLA,
Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et al.
2023) and R (R Core Team 2026), with figures drawn by ggplot2 (Wickham
2016). The [Julia vignette](../15_glmm_counts_binary.qmd) fits the same
models with IntegratedNestedLaplaceApproximation.jl.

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

Fifty water fleas (*Ceriodaphnia dubia*) were kept, ten each, at five
concentrations `conc` of the herbicide nitrofen, and their live
offspring `live` were counted in each of three broods (Davison and
Hinkley 1997). The data come from the boot package, and are exported,
one row per flea and brood, by the vignettes’ `export_data.R`:

``` r
nitrofen <- read.csv("../nitrofen.csv")
nitrofen$sconc <- nitrofen$conc / 300
nitrofen$brood <- factor(nitrofen$brood)
head(nitrofen, 3)
```

      id conc brood live sconc
    1  1    0     1    3     0
    2  1    0     2   14     0
    3  1    0     3   10     0

``` r
ggplot(nitrofen, aes(conc, live, shape = brood)) +
    geom_point(position = position_dodge(width = 25)) +
    labs(x = "nitrofen concentration (micrograms per litre)", y = "live offspring") +
    theme_minimal()
```

<div id="fig-nitrofen">

![](15_glmm_counts_binary_files/figure-commonmark/fig-nitrofen-1.svg)

Figure 1: Live offspring of the water fleas against the concentration of
nitrofen, by brood.

</div>

## The model

The counts are Poisson, with a log rate that depends on the scaled
concentration (`sconc`, `conc`/300), the brood and their interaction,
and a random effect for each flea, with R-INLA’s default priors (Wang et
al. 2018, ch. 5):

$$\text{live}_{ij} \sim \text{Poisson}(\lambda_{ij}), \qquad
\log\lambda_{ij} = \beta_j + \gamma_j\,\text{sconc}_i + u_i, \qquad u_i \sim N(0, \sigma_u^2),$$

for flea $i$ and brood $j$.

``` r
formula_flea <- live ~ sconc * brood + f(id, model = "iid")
```

## Fitting the model

`control.compute` asks for DIC, WAIC and the conditional predictive
ordinates (CPO) and probability integral transforms (PIT) of the
observations (Held et al. 2010):

``` r
compute <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
fit_flea <- inla(formula_flea, family = "poisson", data = nitrofen, control.compute = compute)
```

## Results

### Fixed effects

``` r
fit_flea$summary.fixed
```

                        mean        sd 0.025quant    0.5quant 0.975quant
    (Intercept)   1.63596551 0.1364180  1.3674492  1.63616846  1.9033383
    sconc        -0.04215731 0.2186097 -0.4744736 -0.04115322  0.3843907
    brood2        1.16796974 0.1376614  0.8985200  1.16779586  1.4384076
    brood3        1.35050798 0.1350593  1.0861972  1.35032167  1.6158776
    sconc:brood2 -1.66845762 0.2485082 -2.1574148 -1.66787617 -1.1828012
    sconc:brood3 -1.82602487 0.2449938 -2.3082155 -1.82539707 -1.3473988
                        mode          kld
    (Intercept)   1.63617141 6.154534e-09
    sconc        -0.04117165 1.110990e-08
    brood2        1.16779447 4.535452e-10
    brood3        1.35032019 5.352392e-10
    sconc:brood2 -1.66787058 1.437171e-09
    sconc:brood3 -1.82539116 1.727579e-09

On the scale of the counts, the exponentials of the effects are
multiplicative:

``` r
exp(fit_flea$summary.fixed[-1, c("0.025quant", "0.5quant", "0.975quant")])
```

                 0.025quant  0.5quant 0.975quant
    sconc        0.62221250 0.9596821  1.4687192
    brood2       2.45596555 3.2148987  4.2139801
    brood3       2.96298497 3.8586666  5.0323021
    sconc:brood2 0.11562364 0.1886473  0.3064192
    sconc:brood3 0.09943854 0.1611536  0.2599155

In the first brood the concentration has no clear effect: the
multiplicative effect of 300 µg/l has a 95% credible interval from 0.62
to 1.47. At concentration 0 the second and third broods are three to
four times as large as the first, but the herbicide reduces them
sharply: the interactions multiply the effect of 300 µg/l by about 0.19
in the second brood and 0.16 in the third, relative to the first.

### The fleas’ random effects

``` r
fit_flea$summary.hyperpar
```

                         mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for id 13.17623 6.043194   5.785169 11.85388    28.1897 9.995884

``` r
inla.emarginal(function(x) 1 / sqrt(x), fit_flea$marginals.hyperpar[[1]])
```

    [1] 0.2934424

The fleas differ: the posterior mean of the standard deviation of their
effects is about 0.29, so that a flea one standard deviation above the
average has about a third more offspring.

### Model checking

The CPO of an observation is its predictive density given all the
others; the observations with the smallest CPO are those the model
predicts worst:

``` r
ggplot(data.frame(observation = seq_len(nrow(nitrofen)), cpo = fit_flea$cpo$cpo), aes(observation, log(cpo))) +
    geom_point() +
    labs(x = "observation", y = "log CPO") +
    theme_minimal()
```

<div id="fig-cpo">

![](15_glmm_counts_binary_files/figure-commonmark/fig-cpo-1.svg)

Figure 2: Logarithms of the conditional predictive ordinates of the
counts.

</div>

``` r
nitrofen[which.min(fit_flea$cpo$cpo), ]
```

        id conc brood live    sconc
    134 45  310     2   10 1.033333

The count the model predicts worst is flea 45’s 10 offspring in its
second brood, at the highest concentration, 310 µg/l, at which the other
nine fleas had none in their second brood.

## Overdispersion

An observation-level random effect, `f(obs, model = "iid")` with one
level for each count, allows for more variation than the Poisson’s,
beyond the fleas’ own:

``` r
nitrofen$obs <- seq_len(nrow(nitrofen))
fit_overdispersed <- inla(live ~ sconc * brood + f(id, model = "iid") + f(obs, model = "iid"), family = "poisson",
                          data = nitrofen, control.compute = compute)
fit_overdispersed$summary.hyperpar
```

                             mean           sd  0.025quant    0.5quant  0.975quant
    Precision for id     12.74672     5.088121    5.726196    11.78833    25.40468
    Precision for obs 22048.93974 24167.201508 1473.085170 14474.27772 86215.26901
                            mode
    Precision for id    10.08959
    Precision for obs 4017.67357

``` r
counts_fits <- list("flea effects" = fit_flea, "flea and observation effects" = fit_overdispersed)
data.frame(model = names(counts_fits), DIC = sapply(counts_fits, function(f) f$dic$dic),
           WAIC = sapply(counts_fits, function(f) f$waic$waic), row.names = NULL)
```

                             model      DIC     WAIC
    1                 flea effects 786.5117 795.5434
    2 flea and observation effects 786.5607 795.2269

The observation-level effects are negligible: their precision is large,
with a posterior median of about 15,000, so that their standard
deviation is about 0.01, and DIC and WAIC hardly change. Given the
fleas’ effects, the counts show no overdispersion.

## A binary GLMM with AR(1) effects

The Ohio data record whether each of 537 children wheezed (`resp`) at
ages 7, 8, 9 and 10 (`age`, from -2 to 1), and whether their mother
smoked in the first year of the study (`smoke`) (Fitzmaurice and Laird
1993). They are distributed with brinla under the GNU General Public
License, so they are not part of this repository: this vignette reads
them from brinla’s repository, at a fixed commit, and writes the CSV
file that the Julia vignette reads (render this vignette first).

``` r
brinla <- "https://raw.githubusercontent.com/julianfaraway/brinla/80c4ea33c4319f194d9212e8b9dfde34396be662"
connection <- url(paste0(brinla, "/data/ohio.rda"), "rb")
compressed <- readBin(connection, "raw", 1e7)
close(connection)
load(rawConnection(memDecompress(compressed, "unknown")))
write.csv(ohio, "../ohio.csv", row.names = FALSE)
c(children = length(unique(ohio$id)), wheezes = sum(ohio$resp), smoking_mothers = sum(ohio$smoke) / 4)
```

           children         wheezes smoking_mothers 
                537             326             187 

The log odds of wheezing depend on the age, as a factor (`agef`, in
years), and on the mother’s smoking. Each child has a random effect: a
random intercept, the same at every visit, or an AR(1) process over the
four visits (`visit`), with `replicate` giving each child (`child`) an
independent copy of the process, all sharing its hyperparameters (Wang
et al. 2018, ch. 5):

``` r
ohio$agef <- factor(ohio$age + 9)
ohio$visit <- ohio$age + 3
ohio$child <- ohio$id + 1
compute <- list(dic = TRUE, waic = TRUE)
fit_intercept <- inla(resp ~ agef + smoke + f(child, model = "iid"), family = "binomial", data = ohio,
                      control.compute = compute)
fit_ar1 <- inla(resp ~ agef + smoke + f(visit, model = "ar1", replicate = child), family = "binomial",
                data = ohio, control.compute = compute)
fit_intercept$summary.hyperpar
```

                             mean         sd 0.025quant  0.5quant 0.975quant
    Precision for child 0.2709768 0.04608968   0.192441 0.2669378  0.3725032
                             mode
    Precision for child 0.2591549

``` r
fit_ar1$summary.fixed
```

                       mean        sd  0.025quant    0.5quant 0.975quant
    (Intercept) -2.75922579 0.2208045 -3.21008865 -2.75383635 -2.3408080
    agef8        0.08113717 0.1922503 -0.29577250  0.08109539  0.4582849
    agef9       -0.04543535 0.1956195 -0.42925473 -0.04537635  0.3380453
    agef10      -0.56479711 0.2097401 -0.97735158 -0.56438118 -0.1546274
    smoke        0.38724374 0.2420450 -0.08572812  0.38642210  0.8649020
                       mode          kld
    (Intercept) -2.75427257 1.426407e-07
    agef8        0.08109529 1.374568e-11
    agef9       -0.04537699 2.487193e-11
    agef10      -0.56438490 1.051943e-09
    smoke        0.38642943 6.889170e-09

``` r
fit_ar1$summary.hyperpar
```

                             mean         sd 0.025quant  0.5quant 0.975quant
    Precision for visit 0.2630054 0.04583991  0.1846772 0.2589767  0.3645959
    Rho for visit       0.9849141 0.01527430  0.9440816 0.9896432  0.9988544
                             mode
    Precision for visit 0.2509131
    Rho for visit       0.9967938

The odds ratios of the ages, against age 7, and of the mother’s smoking:

``` r
exp(fit_ar1$summary.fixed[-1, c("0.025quant", "0.5quant", "0.975quant")])
```

           0.025quant  0.5quant 0.975quant
    agef8   0.7439567 1.0844743  1.5813595
    agef9   0.6509941 0.9556378  1.4022040
    agef10  0.3763064 0.5687120  0.8567344
    smoke   0.9178437 1.4717058  2.3747733

Wheezing is less likely at age 10 than at 7, with an odds ratio of about
0.57 (95% credible interval 0.38 to 0.86), and more likely for the
children of smoking mothers, with an odds ratio of about 1.5, whose 95%
interval, from 0.92 to 2.37, includes 1.

``` r
binary_fits <- list("random intercepts" = fit_intercept, "AR(1)" = fit_ar1)
data.frame(model = names(binary_fits), DIC = sapply(binary_fits, function(f) f$dic$dic),
           WAIC = sapply(binary_fits, function(f) f$waic$waic), row.names = NULL)
```

                  model      DIC     WAIC
    1 random intercepts 1522.927 1465.002
    2             AR(1) 1415.138 1381.162

DIC and WAIC prefer the AR(1) process to the random intercepts, by about
110 and 85. Its correlation between successive visits is high, about
0.98, so that a child’s effect changes slowly from visit to visit; the
random intercept, which cannot change at all, fits the data worse.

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
official_fits <- list(flea = fit_flea, overdispersed = fit_overdispersed, intercept = fit_intercept, ar1 = fit_ar1)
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
forked <- with_rinla_fork(function(nitrofen, ohio) {
    counts <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
    binary <- list(dic = TRUE, waic = TRUE)
    fits <- list(
        flea = inla(live ~ sconc * brood + f(id, model = "iid"), family = "poisson", data = nitrofen,
                    control.compute = counts),
        overdispersed = inla(live ~ sconc * brood + f(id, model = "iid") + f(obs, model = "iid"),
                             family = "poisson", data = nitrofen, control.compute = counts),
        intercept = inla(resp ~ agef + smoke + f(child, model = "iid"), family = "binomial", data = ohio,
                         control.compute = binary),
        ar1 = inla(resp ~ agef + smoke + f(visit, model = "ar1", replicate = child), family = "binomial",
                   data = ohio, control.compute = binary))
    list(fits = fits, build = rinla_build())
}, nitrofen = nitrofen, ohio = ohio)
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
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         |     flea | overdispersed | intercept |     ar1 |
|:------------------------|---------:|--------------:|----------:|--------:|
| log marginal likelihood | -1.1e-08 |      -8.3e-08 |  -5.8e-07 | 4.4e-06 |
| fixed effects (sd)      |  8.8e-08 |       9.0e-08 |   7.7e-08 | 3.6e-06 |
| hyperparameters (sd)    |  1.9e-08 |       1.2e-05 |   2.7e-07 | 6.4e-05 |

The differences are tiny. As refits with the official program plus one
fix show, the fix of the skewness correction of the hyperparameters’
standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
accounts for those of the hyperparameters and of the marginal
likelihoods, and that of the units of the variational Bayes correction
of the means (van Niekerk and Rue 2024) ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
for the last digits of the fixed effects.

## Summary

In this vignette we:

1.  Read the offspring counts of 50 water fleas, and the wheezing of 537
    children.
2.  Fitted a Poisson GLMM with a random effect for each flea, read its
    effects as multiplicative, and checked it with its conditional
    predictive ordinates.
3.  Added an observation-level random effect for overdispersion, and
    compared the two models by DIC and WAIC.
4.  Fitted binary GLMMs with a random intercept for each child, or an
    AR(1) process over its visits replicated for each child, and
    compared them by DIC and WAIC.
5.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-davison1997bootstrap" class="csl-entry">

Davison, A. C., and D. V. Hinkley. 1997. *Bootstrap Methods and Their
Application*. Cambridge University Press.
<https://doi.org/10.1017/CBO9780511802843>.

</div>

<div id="ref-faraway2024worked" class="csl-entry">

Faraway, Julian. 2024. *Worked R Examples*. GitHub repository
julianfaraway/rexamples (mixed effect models fitted with lme4, INLA,
Stan, brms and mgcv). <https://github.com/julianfaraway/rexamples>.

</div>

<div id="ref-fitzmaurice1993likelihood" class="csl-entry">

Fitzmaurice, Garrett M., and Nan M. Laird. 1993. “A Likelihood-Based
Method for Analysing Longitudinal Binary Responses.” *Biometrika* 80
(1): 141–51. <https://doi.org/10.1093/biomet/80.1.141>.

</div>

<div id="ref-fong2010bayesian" class="csl-entry">

Fong, Y., H. Rue, and J. Wakefield. 2010. “Bayesian Inference for
Generalized Linear Mixed Models.” *Biostatistics* 11 (3): 397–412.
<https://doi.org/10.1093/biostatistics/kxp053>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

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

</div>
