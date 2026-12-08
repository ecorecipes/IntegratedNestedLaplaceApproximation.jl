# Linear mixed models for designed experiments, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Variance components](#variance-components)
  - [Comparison with lme4](#comparison-with-lme4)
  - [The operators’ effects](#the-operators-effects)
- [Randomised blocks](#randomised-blocks)
- [Split plots](#split-plots)
- [Nested effects](#nested-effects)
- [Crossed effects](#crossed-effects)
- [The z model](#the-z-model)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **linear mixed model** adds random effects to a linear model, one for
each level of a factor whose levels are a sample from a larger
population, such as the operators of a machine, the blends of a raw
material or the fields of a farm:

$$y_i = \mathbf{x}_i^\top \boldsymbol\beta + \sum_{k} u_{k, g_k(i)} + \varepsilon_i, \qquad
u_{k, l} \sim N(0, \sigma_k^2), \qquad \varepsilon_i \sim N(0, \sigma_\varepsilon^2),$$

where $g_k(i)$ is the level of factor $k$ of observation $i$. The
**variance components** $\sigma_k^2$ say how much of the variation each
factor carries. Designed experiments arrange the factors in typical
ways: a single random factor, randomised blocks, split plots, nested
factors and crossed factors. In a Bayesian fit each $\sigma_k$ has a
prior, here a penalised complexity (PC) prior (Simpson et al. 2017), and
the posteriors of the standard deviations are the results of interest.

| Term | Meaning |
|:---|:---|
| $y_i$ | a response |
| $\boldsymbol\beta$ | the fixed effects (treatments) |
| $u_{k,l}$, $\sigma_k$ | the random effect of level $l$ of factor $k$, and its standard deviation |
| $\varepsilon_i$, $\sigma_\varepsilon$ | the residual, and its standard deviation |
| $U$ | the upper limit of a PC prior, $P(\sigma_k > U) = 0.01$ |

The vignette follows Faraway’s worked examples of designed experiments
with INLA (Faraway 2024), from his book (Faraway 2016), whose data are
in the faraway package (Faraway 2025), and Gómez-Rubio (2020, ch. 4).
The models are fitted with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et
al. 2023) and R (R Core Team 2026), and compared with restricted maximum
likelihood fits of lme4 (Bates et al. 2015), with figures drawn by
ggplot2 (Wickham 2016). The [Julia vignette](../13_lmm_designs.qmd) fits
the same models with IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(lme4)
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

The five experiments are datasets of the faraway package (Faraway 2025),
distributed under the GNU General Public License, so they are not part
of this repository: this vignette writes them to the CSV files that the
Julia vignette reads (render it first). They are described as they are
used below.

``` r
data(pulp, penicillin, irrigation, eggs, abrasion, package = "faraway")
designs <- list(pulp = pulp, penicillin = penicillin, irrigation = irrigation, eggs = eggs, abrasion = abrasion)
for (name in names(designs)) write.csv(designs[[name]], paste0("../", name, ".csv"), row.names = FALSE)
sapply(designs, dim)
```

         pulp penicillin irrigation eggs abrasion
    [1,]   20         20         16   48       16
    [2,]    2          3          4    4        4

## The model

The brightness of paper pulp (`bright`) was measured five times under
each of four operators (`operator`, a to d) of the machinery (Faraway
2016). The operators are a sample of all who might run the machine, so
their effects are random:

$$\text{bright}_{ij} = \mu + \alpha_i + \varepsilon_{ij}, \qquad
\alpha_i \sim N(0, \sigma_\alpha^2), \qquad \varepsilon_{ij} \sim N(0, \sigma_\varepsilon^2).$$

As Faraway (2024) does, the operators’ standard deviation gets a PC
prior with $P(\sigma_\alpha > U) = 0.01$, where $U$ is three times the
residual standard deviation of the model without random effects; here,
with only an intercept, three times the standard deviation of the data.
$U$ is rounded to two significant digits. The residual precision has
R-INLA’s default prior.

``` r
pc_prior <- function(lm_formula, data) {
    U <- signif(3 * sd(residuals(lm(lm_formula, data))), 2)
    list(prec = list(prior = "pc.prec", param = c(U, 0.01)))
}
pulp_prior <- pc_prior(bright ~ 1, pulp)
pulp_prior$prec$param
```

    [1] 1.20 0.01

## Fitting the model

``` r
fit_pulp <- inla(bright ~ f(operator, model = "iid", hyper = pulp_prior), data = pulp)
```

## Results

### Fixed effects

``` r
fit_pulp$summary.fixed
```

                mean        sd 0.025quant 0.5quant 0.975quant mode          kld
    (Intercept) 60.4 0.1709566    60.0526     60.4    60.7474 60.4 0.0004138642

### Variance components

The posteriors of the standard deviations are those of $1/\sqrt{\tau}$
for each precision $\tau$:

``` r
sd_summary <- function(fit) {
    s <- t(sapply(fit$marginals.hyperpar, function(m) {
        z <- inla.zmarginal(inla.tmarginal(function(t) 1 / sqrt(t), m), silent = TRUE)
        c(mean = z$mean, lower = z$quant0.025, upper = z$quant0.975)
    }))
    rownames(s) <- sub("Precision for", "SD of", rownames(s))
    s
}
sd_summary(fit_pulp)
```

                                         mean     lower     upper
    SD of the Gaussian observations 0.3178817 0.2292976 0.4379398
    SD of operator                  0.2872754 0.1082884 0.6163753

``` r
sd_densities <- do.call(rbind, lapply(1:2, function(k) {
    m <- inla.smarginal(inla.tmarginal(function(t) 1 / sqrt(t), fit_pulp$marginals.hyperpar[[k]]))
    data.frame(sd = m$x, density = m$y, term = c("residual", "operator")[k])
}))
ggplot(sd_densities, aes(sd, density, linetype = term)) +
    geom_line() +
    coord_cartesian(xlim = c(0, 1.5)) +
    labs(x = "standard deviation", y = "posterior density", linetype = NULL) +
    theme_minimal()
```

<div id="fig-pulp">

![](13_lmm_designs_files/figure-commonmark/fig-pulp-1.svg)

Figure 1: Posterior densities of the standard deviations of the
operators’ effects and of the residuals of the pulp brightness.

</div>

The operators’ standard deviation, with a posterior mean of about 0.29,
is about as large as the residual one, about 0.32, but much less
certain: its 95% credible interval runs from about 0.1 to 0.6, as four
operators say little about it.

### Comparison with lme4

lme4 fits the same model by restricted maximum likelihood (REML); its
estimates of the standard deviations:

``` r
lmer_sds <- function(fit) {
    v <- as.data.frame(VarCorr(fit))
    setNames(v$sdcor, v$grp)
}
lme4_fits <- list(pulp = lmer(bright ~ 1 + (1 | operator), pulp))
lmer_sds(lme4_fits$pulp)
```

     operator  Residual 
    0.2609278 0.3259601 

lme4’s estimates, 0.26 and 0.33, are close to the posterior means; the
posterior of the operators’ standard deviation adds the uncertainty that
REML’s point estimate leaves out.

### The operators’ effects

``` r
fit_pulp$summary.random$operator
```

      ID       mean        sd 0.025quant   0.5quant 0.975quant        mode
    1  a -0.1128314 0.1897999 -0.5170250 -0.1011091  0.2485991 -0.06698666
    2  b -0.2397863 0.2011027 -0.6731294 -0.2259555  0.1095435 -0.19666552
    3  c  0.1551601 0.1927187 -0.2004022  0.1416967  0.5687330  0.10505820
    4  d  0.1974998 0.1964922 -0.1536093  0.1834440  0.6207850  0.15194257
               kld
    1 0.0001935307
    2 0.0001289188
    3 0.0001754280
    4 0.0001545015

## Randomised blocks

The yield of penicillin (`yield`) was measured under four treatments
(`treat`, A to D) in each of five blends of corn steep liquor (`blend`),
the blocks, a raw material that varies (Faraway 2016). The treatments
are fixed effects and the blends random:

$$\text{yield}_{ij} = \mu + \tau_i + b_j + \varepsilon_{ij}, \qquad b_j \sim N(0, \sigma_b^2).$$

``` r
penicillin_prior <- pc_prior(yield ~ treat, penicillin)
fit_penicillin <- inla(yield ~ treat + f(blend, model = "iid", hyper = penicillin_prior), data = penicillin)
fit_penicillin$summary.fixed
```

                      mean       sd 0.025quant   0.5quant 0.975quant       mode
    (Intercept) 84.0302373 2.617882 78.8336158 84.0291575  89.233343 84.0292356
    treatB       0.9660889 2.753810 -4.5060781  0.9684604   6.423974  0.9681155
    treatC       4.9507726 2.753852 -0.5247681  4.9542348  10.405455  4.9537288
    treatD       1.9622598 2.753819 -3.5107476  1.9649040   7.419341  1.9645188
                         kld
    (Intercept) 7.873692e-06
    treatB      1.788904e-07
    treatC      1.796793e-07
    treatD      1.790593e-07

``` r
sd_summary(fit_penicillin)
```

                                        mean    lower    upper
    SD of the Gaussian observations 4.191349 2.885942 6.005687
    SD of blend                     3.661301 1.486903 7.444971

``` r
lme4_fits$penicillin <- lmer(yield ~ treat + (1 | blend), penicillin)
lmer_sds(lme4_fits$penicillin)
```

       blend Residual 
    3.433900 4.339739 

The treatments’ effects are small against their uncertainty: the 95%
intervals of all three include 0. The blends’ standard deviation, about
3.7, is comparable to the residual one, about 4.2; lme4’s estimates are
3.4 and 4.3.

## Split plots

Four irrigation methods (`irrigation`) were applied to eight fields
(`field`), two each, and two varieties (`variety`) were sown in two
plots of each field (Faraway 2016). The irrigation varies only between
fields, the whole plots, and the variety within them, the split plots.
The fields are random:

$$\text{yield}_{ijk} = \mu + \iota_i + v_j + f_k + \varepsilon_{ijk}, \qquad f_k \sim N(0, \sigma_f^2).$$

``` r
irrigation_prior <- pc_prior(yield ~ irrigation + variety, irrigation)
fit_irrigation <- inla(yield ~ irrigation + variety + f(field, model = "iid", hyper = irrigation_prior),
                       data = irrigation)
fit_irrigation$summary.fixed
```

                       mean        sd 0.025quant   0.5quant 0.975quant       mode
    (Intercept)  38.4725866 2.9148862 32.6549242 38.4663662  44.328701 38.4677791
    irrigationi2  0.9445026 4.1002967 -7.2927942  0.9518096   9.136765  0.9501626
    irrigationi3  0.5479561 4.1002797 -7.6878321  0.5547880   8.741654  0.5532536
    irrigationi4  4.0177377 4.1004676 -4.2313362  4.0287275  12.198956  4.0262073
    varietyv2     0.7497416 0.5862389 -0.4189331  0.7497715   1.918227  0.7497637
                          kld
    (Intercept)  1.678946e-05
    irrigationi2 1.765974e-05
    irrigationi3 1.765207e-05
    irrigationi4 1.773910e-05
    varietyv2    2.366989e-05

``` r
sd_summary(fit_irrigation)
```

                                        mean     lower    upper
    SD of the Gaussian observations 1.131140 0.7035291 1.784522
    SD of field                     4.020198 2.1511333 7.109310

``` r
lme4_fits$irrigation <- lmer(yield ~ irrigation + variety + (1 | field), irrigation)
lmer_sds(lme4_fits$irrigation)
```

       field Residual 
    4.067050 1.194033 

The fields vary much more than the plots within them, with standard
deviations of about 4.0 against 1.1, close to lme4’s 4.1 and 1.2. The
irrigation methods, compared between only eight fields, have effects
whose intervals all include 0, while the varieties, compared within
fields, differ by about 0.75, give or take 1.2.

## Nested effects

A homogeneous dried egg powder was divided into samples, sent to six
laboratories (`Lab`), each of which gave two samples, labelled G and H
(`Sample`), to each of two technicians (`Technician`), who each measured
the fat content (`Fat`) twice (Faraway 2016). The technicians are nested
within laboratories and the samples within technicians: a technician
“one” of laboratory I is not that of laboratory II. Indices of the
technicians and samples within their laboratories make the nesting
explicit:

$$\text{Fat}_{ijkl} = \mu + L_i + T_{ij} + S_{ijk} + \varepsilon_{ijkl}.$$

``` r
eggs$labtech <- paste(eggs$Lab, eggs$Technician)
eggs$labtechsamp <- paste(eggs$Lab, eggs$Technician, eggs$Sample)
eggs_prior <- pc_prior(Fat ~ 1, eggs)
fit_eggs <- inla(Fat ~ f(Lab, model = "iid", hyper = eggs_prior) + f(labtech, model = "iid", hyper = eggs_prior) +
                     f(labtechsamp, model = "iid", hyper = eggs_prior), data = eggs)
sd_summary(fit_eggs)
```

                                          mean      lower     upper
    SD of the Gaussian observations 0.08259765 0.06304652 0.1072288
    SD of Lab                       0.07812245 0.02179889 0.1779992
    SD of labtech                   0.09256620 0.04008765 0.1878413
    SD of labtechsamp               0.06495533 0.02884980 0.1256712

``` r
lme4_fits$eggs <- lmer(Fat ~ 1 + (1 | Lab / Technician / Sample), eggs)
lmer_sds(lme4_fits$eggs)
```

    Sample:Technician:Lab        Technician:Lab                   Lab 
               0.05535854            0.08354774            0.07694083 
                 Residual 
               0.08482829 

Each level adds variation of a similar size, standard deviations of
about 0.06 to 0.09: the laboratories, the technicians within them and
even the samples labelled G and H, which were identical. lme4’s
estimates agree, apart from the samples’, 0.055.

## Crossed effects

Four materials (`material`, A to D) were tested for wear (`wear`) in
four runs (`run`) of a machine with four positions (`position`), in a
Latin square: each material once in each run and each position (Faraway
2016). Runs and positions are crossed random effects:

$$\text{wear}_{ijk} = \mu + m_i + r_j + p_k + \varepsilon_{ijk}.$$

``` r
abrasion_prior <- pc_prior(wear ~ material, abrasion)
fit_abrasion <- inla(wear ~ material + f(run, model = "iid", hyper = abrasion_prior) +
                         f(position, model = "iid", hyper = abrasion_prior), data = abrasion)
fit_abrasion$summary.fixed
```

                     mean       sd 0.025quant  0.5quant 0.975quant      mode
    (Intercept) 264.45149 8.022158  248.49431 264.47026  280.30945 264.47128
    materialB   -43.87835 5.058470  -53.58541 -44.00129  -33.45708 -43.99309
    materialC   -22.40947 5.044867  -32.14565 -22.51327  -12.06969 -22.50609
    materialD   -33.51406 5.051620  -43.23461 -33.62777  -23.13266 -33.62004
                         kld
    (Intercept) 1.242095e-07
    materialB   1.693966e-07
    materialC   1.582314e-07
    materialD   1.636367e-07

``` r
sd_summary(fit_abrasion)
```

                                         mean    lower    upper
    SD of the Gaussian observations  7.097395 4.785273 10.30405
    SD of run                        8.803665 5.291980 13.57922
    SD of position                  10.597577 6.572454 16.18165

``` r
lme4_fits$abrasion <- lmer(wear ~ material + (1 | run) + (1 | position), abrasion)
lmer_sds(lme4_fits$abrasion)
```

          run  position  Residual 
     8.178987 10.347101  7.826238 

Materials B, C and D wear less than A, by about 44, 22 and 34. The runs
and the positions vary about as much as the residuals, with posterior
means of their standard deviations of about 9 to 10 for the runs and 11
to 12 for the positions, against lme4’s 8.2 and 10.3; with 16
observations, all three are uncertain.

## The z model

A random effect can also be given by its design matrix $\mathbf{Z}$,
with one column per level, as R-INLA’s `z` model: $\mathbf{Z}\mathbf{u}$
with $\mathbf{u} \sim N(\mathbf{0}, \sigma^2 \mathbf{I})$. The index of
the term numbers the observations. With the indicators of the operators
as $\mathbf{Z}$, it is the pulp model again:

``` r
Z <- model.matrix(~ 0 + operator, pulp)
pulp$obs <- seq_len(nrow(pulp))
fit_pulp_z <- inla(bright ~ f(obs, model = "z", Z = Z, hyper = pulp_prior), data = pulp)
rbind(iid = fit_pulp$summary.hyperpar[, c("mean", "sd")], z = fit_pulp_z$summary.hyperpar[, c("mean", "sd")])
```

                                                    mean        sd
    iid.Precision for the Gaussian observations 10.73449  3.579514
    iid.Precision for operator                  21.94338 24.492152
    z.Precision for the Gaussian observations   10.74274  3.621972
    z.Precision for obs                         23.35393 28.952771

R-INLA’s approximations of the two forms differ a little: the posterior
means of the operators’ precision by 0.06 posterior standard deviations.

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
comparison, with lme4’s estimates.

``` r
source("../../rinla_builds.R")
official_fits <- list(pulp = fit_pulp, penicillin = fit_penicillin, irrigation = fit_irrigation, eggs = fit_eggs,
                      abrasion = fit_abrasion, pulp_z = fit_pulp_z)
write_rinla_results(official_fits, "official")
jsonlite::write_json(lapply(lme4_fits, function(fit) as.list(lmer_sds(fit))), "results_lme4.json",
                     auto_unbox = TRUE, digits = I(17), pretty = TRUE)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(pulp, penicillin, irrigation, eggs, abrasion, priors, Z) {
    fits <- list(
        pulp = inla(bright ~ f(operator, model = "iid", hyper = priors$pulp), data = pulp),
        penicillin = inla(yield ~ treat + f(blend, model = "iid", hyper = priors$penicillin), data = penicillin),
        irrigation = inla(yield ~ irrigation + variety + f(field, model = "iid", hyper = priors$irrigation),
                          data = irrigation),
        eggs = inla(Fat ~ f(Lab, model = "iid", hyper = priors$eggs) + f(labtech, model = "iid", hyper = priors$eggs) +
                        f(labtechsamp, model = "iid", hyper = priors$eggs), data = eggs),
        abrasion = inla(wear ~ material + f(run, model = "iid", hyper = priors$abrasion) +
                            f(position, model = "iid", hyper = priors$abrasion), data = abrasion),
        pulp_z = inla(bright ~ f(obs, model = "z", Z = Z, hyper = priors$pulp), data = pulp))
    list(fits = fits, build = rinla_build())
}, pulp = pulp, penicillin = penicillin, irrigation = irrigation, eggs = eggs, abrasion = abrasion,
   priors = list(pulp = pulp_prior, penicillin = penicillin_prior, irrigation = irrigation_prior, eggs = eggs_prior,
                 abrasion = abrasion_prior), Z = Z)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-53cccf2"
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

|            | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:-----------|------------------------:|-------------------:|---------------------:|
| pulp       |                -8.2e-03 |            1.2e-03 |              8.8e-02 |
| penicillin |                -4.6e-03 |            1.4e-03 |              9.4e-02 |
| irrigation |                 9.8e-04 |            2.4e-03 |              2.8e-03 |
| eggs       |                -1.6e-06 |            2.0e-07 |              5.4e-06 |
| abrasion   |                -7.1e-01 |            9.1e-02 |              6.0e-01 |
| pulp_z     |                 3.4e-03 |            1.3e-03 |              7.9e-02 |

As refits with the official program plus one fix, and with earlier
forks, show, the differences come from three fixes. For the crossed
effects, R-INLA’s optimiser stops short of the mode of the
hyperparameters, and falls back on a “stupid” local search, whose step
the official build grows only once ([R-INLA bug
111](https://github.com/ecorecipes/r-inla/tree/fix/111-stupid-search-counter)).
That fix brings the official fit’s differences from the forked build’s
down from 0.6 to 0.26 posterior standard deviations in the
hyperparameters, and from 0.7 to 0.01 in the log marginal likelihood.
The fix of the skewness correction of the hyperparameters’ standard
deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
changes the fits by less than 0.007 posterior standard deviations. The
fix of the log posterior of the hyperparameters for Gaussian data
([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits))
changes them by up to 0.1, and the crossed effects’ by 0.26: R-INLA
computes it from the likelihood’s expansion about zero, whose terms
cancel and lose digits, and the fix takes the log densities at the mode,
the same in exact arithmetic. The eggs’ fat contents, about 0.4, lose
almost none: their fit changes by less than 1e-5.

## Summary

In this vignette we:

1.  Wrote five designed experiments from the faraway package to CSV
    files.
2.  Fitted linear mixed models with one random factor, randomised
    blocks, split plots, nested factors and crossed factors, with PC
    priors on the standard deviations of the random effects.
3.  Summarised the variance components as posteriors of standard
    deviations, and compared them with lme4’s REML estimates.
4.  Coded a random effect by its design matrix with the `z` model.
5.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bates2015fitting" class="csl-entry">

Bates, Douglas, Martin Mächler, Ben Bolker, and Steve Walker. 2015.
“Fitting Linear Mixed-Effects Models Using
<span class="nocase">lme4</span>.” *Journal of Statistical Software* 67
(1): 1–48. <https://doi.org/10.18637/jss.v067.i01>.

</div>

<div id="ref-faraway2024worked" class="csl-entry">

Faraway, Julian. 2024. *Worked R Examples*. GitHub repository
julianfaraway/rexamples (mixed effect models fitted with lme4, INLA,
Stan, brms and mgcv). <https://github.com/julianfaraway/rexamples>.

</div>

<div id="ref-faraway2025faraway" class="csl-entry">

Faraway, Julian. 2025. *Faraway: Datasets and Functions for Books by
Julian Faraway*. <https://CRAN.R-project.org/package=faraway>.

</div>

<div id="ref-faraway2016extending" class="csl-entry">

Faraway, Julian J. 2016. *Extending the Linear Model with R: Generalized
Linear, Mixed Effects and Nonparametric Regression Models, Second
Edition*. 2nd ed. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781315382722>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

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
