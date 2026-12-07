# Conditional logistic regression and step-selection functions, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Land use](#land-use)
  - [Distance to the centre](#distance-to-the-centre)
  - [The fishers’ slopes](#the-fishers-slopes)
- [Random slopes and uncertainty](#random-slopes-and-uncertainty)
- [The Poisson trick](#the-poisson-trick)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **step-selection function** describes how an animal chooses where to
go. Each observed step, from one location of a tracked animal to the
next, is matched with a few steps it could have taken instead, the
**available** steps, and the habitat at the end of the **used** step is
compared with that at the ends of the available ones. The used and
available steps of step $n$ form a **stratum**, of which exactly one is
used ($y_{nj} = 1$), so the model is a **conditional logistic
regression**:

$$P(y_{nj} = 1 \mid \text{stratum } n) = \frac{\exp(\eta_{nj})}{\sum_{i} \exp(\eta_{ni})},
\qquad \eta_{nj} = \mathbf{x}_{nj}^\top \boldsymbol\beta,$$

where the sum is over the steps of the stratum. Its likelihood is that
of a Poisson model with an intercept $\alpha_n$ for each stratum (Baker
1994):

$$y_{nj} \sim \text{Poisson}(\mu_{nj}), \qquad \log \mu_{nj} = \alpha_n + \eta_{nj}.$$

Muff et al. (2020) fit it with INLA by making the intercepts a random
effect, $\alpha_n \sim N(0, \tau_\alpha^{-1})$, with the precision
$\tau_\alpha$ fixed at a tiny value, $10^{-6}$: so vague a prior leaves
the intercepts free, as fixed effects would be, at the cost of a random
effect. Animals differ in what they select, so the coefficients can vary
between animals as **random slopes**.

| Term | Meaning |
|:---|:---|
| $y_{nj}$ | 1 for the used step of stratum $n$, 0 for an available one |
| $\mathbf{x}_{nj}$, $\boldsymbol\beta$ | the habitat at the end of step $j$, and its coefficients |
| $\alpha_n$ | the intercept of stratum $n$, with fixed precision $10^{-6}$ |
| $\exp(\beta_k)$ | the **relative selection strength** of a unit increase in covariate $k$ |

The vignette follows the R-INLA vignette of Muff et al. (2022) and the
paper of Muff et al. (2020). The data are steps of fishers (*Pekania
pennanti*) tracked by LaPoint et al. (2013). The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and R (R Core
Team 2026), checked against survival’s conditional logistic regression
(Therneau 2026; Therneau and Grambsch 2000), with figures drawn by
ggplot2 (Wickham 2016). The [Julia
vignette](../18_conditional_logit.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(survival)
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

Six fishers, three females and three males, were tracked by GPS in New
York State (LaPoint et al. 2013). R-INLA’s reduced dataset has 100 steps
per fisher, each matched with two available steps (Muff et al. 2022).
`export_data.R` writes it, with the distance to the centre of the
fisher’s range (`dist_cent`) standardised (`dist`):

``` r
fisher <- read.csv("../fisher.csv")
head(fisher)
```

      id sex stratum y landuse dist_cent       dist
    1  2   f       1 1       5 159261.77 -0.8103917
    2  2   f       1 0       5 186670.49 -0.7965313
    3  2   f       1 0       5  80410.81 -0.8502661
    4  2   f       2 1       5 881759.83 -0.4450292
    5  2   f       2 0       5 840998.05 -0.4656422
    6  2   f       2 0       5 881759.83 -0.4450292

The land use at the end of a step (`landuse`) is one of five classes,
coded 1, 2, 3, 5 and 8 in the data. The fishers used about a third of
the locations of class 1 or 5 that were available to them, but very few
of those of class 3:

``` r
table(landuse = fisher$landuse, used = fisher$y)
```

           used
    landuse   0   1
          1 426 242
          2  96  40
          3 109   3
          5 509 304
          8  60  11

## The model

The strata are numbered 1 to 100 within each fisher, so a stratum is
identified by the fisher and the number together; grouping the steps by
the number alone would put six fishers’ steps in one stratum. `step`
numbers the 600 strata:

``` r
fisher$step <- (fisher$id - 1) * 100 + fisher$stratum
c(strata = length(unique(fisher$step)), used_per_stratum = unique(tapply(fisher$y, fisher$step, sum)))
```

                strata used_per_stratum.1 
                   600                  1 

A covariate that is constant within a stratum drops out of the
conditional likelihood, as it changes every step of the stratum alike:
the intercept, which the $\alpha_n$ replace, and the fisher’s sex. The
linear predictor has the land use, as indicators of classes 2, 3, 5 and
8 against class 1, and the standardised distance:

$$\eta_{nj} = \sum_{c \in \{2, 3, 5, 8\}} \beta_c\, \text{landuse}_{c, nj} + (\beta_d + b_{a(n)})\, \text{dist}_{nj},
\qquad b_a \sim N(0, \sigma_b^2),$$

where $b_a$ is fisher $a$’s deviation from the population’s slope
$\beta_d$ of the distance. The fixed effects have R-INLA’s default
prior, $N(0, 1000)$. With six fishers, the data say little about
$\sigma_b$; its prior is a penalised complexity (PC) prior (Simpson et
al. 2017) with $P(\sigma_b > 1) = 0.05$: on the standardised scale, a
slope that differs between fishers by more than 1 would be a large
difference.

``` r
for (class in c(2, 3, 5, 8)) {
    fisher[[paste0("landuse", class)]] <- as.integer(fisher$landuse == class)
}
```

## Fitting the model

The stratum intercepts are an `iid` effect whose log precision starts at
$\log 10^{-6}$ and is fixed there, and the random slopes an `iid` effect
of the fisher weighted by the distance. `-1` drops the intercept. A
model without random slopes comes first:

``` r
stratum_prior <- list(theta = list(initial = log(1e-6), fixed = TRUE))
formula_fixed <- y ~ -1 + landuse2 + landuse3 + landuse5 + landuse8 + dist +
    f(step, model = "iid", hyper = stratum_prior)
fit_fixed <- inla(formula_fixed, family = "poisson", data = fisher)
fit_fixed$summary.fixed
```

                    mean        sd 0.025quant    0.5quant 0.975quant        mode
    landuse2 -0.92785838 0.2770605 -1.4708869 -0.92785838 -0.3848299 -0.92785838
    landuse3 -4.24941244 0.7520774 -5.7234570 -4.24941244 -2.7753678 -4.24941244
    landuse5 -0.01826115 0.1564949 -0.3249855 -0.01826115  0.2884632 -0.01826115
    landuse8 -1.97470960 0.4472923 -2.8513863 -1.97470960 -1.0980329 -1.97470960
    dist     -1.06356485 0.4302196 -1.9067797 -1.06356485 -0.2203500 -1.06356485
                      kld
    landuse2 0.000000e+00
    landuse3 0.000000e+00
    landuse5 0.000000e+00
    landuse8 0.000000e+00
    dist     5.074883e-16

The model with random slopes adds the fishers’ deviations, and six
linear combinations give each fisher’s slope, $\beta_d + b_a$:

``` r
slope_prior <- list(prec = list(prior = "pc.prec", param = c(1, 0.05)))
formula <- y ~ -1 + landuse2 + landuse3 + landuse5 + landuse8 + dist +
    f(step, model = "iid", hyper = stratum_prior) + f(id, dist, model = "iid", hyper = slope_prior)
slopes <- inla.make.lincombs(dist = rep(1, 6), id = diag(6))
fit <- inla(formula, family = "poisson", data = fisher, lincomb = slopes)
summary(fit)
```

    Time used:
        Pre = 0.739, Running = 0.818, Post = 0.06, Total = 1.62 
    Fixed effects:
               mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    landuse2 -0.933 0.278     -1.479   -0.933     -0.387 -0.933   0
    landuse3 -4.256 0.753     -5.732   -4.256     -2.780 -4.256   0
    landuse5 -0.018 0.157     -0.326   -0.018      0.289 -0.018   0
    landuse8 -1.980 0.448     -2.858   -1.980     -1.102 -1.980   0
    dist     -1.064 0.470     -1.987   -1.064     -0.139 -1.064   0

    Linear combinations (derived):
        ID   mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    lc1  1 -1.069 0.477     -2.009   -1.068     -0.132 -1.068   0
    lc2  2 -1.085 0.556     -2.205   -1.080      0.006 -1.081   0
    lc3  3 -1.008 0.543     -2.051   -1.019      0.106 -1.016   0
    lc4  4 -1.051 0.518     -2.068   -1.053     -0.021 -1.053   0
    lc5  5 -1.009 0.600     -2.155   -1.025      0.247 -1.019   0
    lc6  6 -1.163 0.562     -2.350   -1.142     -0.114 -1.147   0

    Random effects:
      Name    Model
        step IID model
       id IID model

    Model hyperparameters:
                        mean       sd 0.025quant 0.5quant 0.975quant mode
    Precision for id 3481.22 45751.91       1.29    29.00   11680.69 2.23

    Marginal log-Likelihood:  -5366.85 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Land use

The exponentiated coefficients are relative selection strengths: how
much more (or less) likely a fisher is to end a step in a class of land
use than in class 1, other things equal (Muff et al. 2020). The
posterior medians and 95% credible intervals:

``` r
landuse <- c("landuse2", "landuse3", "landuse5", "landuse8")
round(exp(fit$summary.fixed[landuse, c("0.5quant", "0.025quant", "0.975quant")]), 3)
```

             0.5quant 0.025quant 0.975quant
    landuse2    0.393      0.228      0.679
    landuse3    0.014      0.003      0.062
    landuse5    0.982      0.722      1.335
    landuse8    0.138      0.057      0.332

The fishers avoided class 3 most strongly, with a relative selection
strength of about 0.014, and classes 2 and 8 less so, about 0.39 and
0.14; they chose class 5 as readily as class 1.

### Distance to the centre

The population’s slope of the standardised distance is negative: other
things equal, a location one standard deviation further from the centre
of the range is about a third as likely to be chosen. The random slopes’
standard deviation, from the posterior of its precision:

``` r
fit$summary.fixed["dist", ]
```

              mean        sd 0.025quant  0.5quant 0.975quant      mode          kld
    dist -1.063703 0.4701506  -1.987074 -1.063906 -0.1391133 -1.063831 4.697863e-08

``` r
sigma <- inla.tmarginal(function(t) exp(-t / 2), fit$internal.marginals.hyperpar[["Log precision for id"]])
unlist(inla.zmarginal(sigma, silent = TRUE)[c("mean", "quant0.025", "quant0.5", "quant0.975")])
```

           mean  quant0.025    quant0.5  quant0.975 
    0.253563207 0.008107793 0.184913251 0.877003147 

Its posterior median is about 0.2, small against the slope itself, about
-1.06, but its interval is wide, reaching about 0.9. The fit’s summary
of the precision itself has a mean in the thousands and a still larger
standard deviation, which mean nothing: under the PC prior the precision
has no mean, as its density falls off only as $\tau^{-3/2}$ for large
$\tau$, and the data do not rule out large precisions, slopes all alike.
The standard deviation $\sigma_b$ is the scale to summarise.

### The fishers’ slopes

<a href="#fig-slopes" class="quarto-xref">Figure 1</a> shows each
fisher’s slope, from the linear combinations, around the population’s:
the fishers differ little, and their slopes are shrunk towards the
population’s.

``` r
fishers <- data.frame(fisher = factor(1:6), median = fit$summary.lincomb.derived$`0.5quant`,
                      lower = fit$summary.lincomb.derived$`0.025quant`,
                      upper = fit$summary.lincomb.derived$`0.975quant`)
population <- fit$summary.fixed["dist", ]
ggplot(fishers, aes(median, fisher)) +
    annotate("rect", xmin = population$`0.025quant`, xmax = population$`0.975quant`, ymin = -Inf, ymax = Inf,
             alpha = 0.15) +
    geom_vline(xintercept = population$`0.5quant`, linetype = "dashed") +
    geom_errorbar(aes(xmin = lower, xmax = upper), width = 0.2, orientation = "y") +
    geom_point() +
    labs(x = "slope of the standardised distance", y = "fisher") +
    theme_minimal()
```

<div id="fig-slopes">

![](18_conditional_logit_files/figure-commonmark/fig-slopes-1.svg)

Figure 1: Posterior medians and 95% credible intervals of each fisher’s
slope of the standardised distance; the band and the dashed line are the
population’s interval and median.

</div>

## Random slopes and uncertainty

Without random slopes, the model treats the fishers’ 600 steps as if
they shared one slope, and the population’s slope is more certain than
the data warrant (Muff et al. 2020). Here the random slopes widen its
posterior standard deviation:

``` r
rbind(fixed_slope = fit_fixed$summary.fixed["dist", c("mean", "sd")],
      random_slopes = fit$summary.fixed["dist", c("mean", "sd")])
```

                       mean        sd
    fixed_slope   -1.063565 0.4302196
    random_slopes -1.063703 0.4701506

by about 9%, little because the fishers’ slopes differ little. The prior
of $\sigma_b$ matters with six fishers. R-INLA’s default prior for a
precision, a gamma distribution with shape 1 and rate
$5 \times 10^{-5}$, has its mass at large precisions, small standard
deviations; under it the random slopes all but vanish:

``` r
formula_default <- y ~ -1 + landuse2 + landuse3 + landuse5 + landuse8 + dist +
    f(step, model = "iid", hyper = stratum_prior) + f(id, dist, model = "iid")
fit_default <- inla(formula_default, family = "poisson", data = fisher)
sigma_default <- inla.tmarginal(function(t) exp(-t / 2), fit_default$internal.marginals.hyperpar[[1]])
unlist(inla.zmarginal(sigma_default, silent = TRUE)[c("mean", "quant0.025", "quant0.5", "quant0.975")])
```

           mean  quant0.025    quant0.5  quant0.975 
    0.011487883 0.003662677 0.008441250 0.040068459 

``` r
fit_default$summary.fixed["dist", c("mean", "sd")]
```

              mean        sd
    dist -1.063569 0.4302816

## The Poisson trick

The Poisson model with free stratum intercepts has the likelihood of the
conditional logistic regression (Baker 1994), so the model without
random slopes should agree with survival’s `clogit()`, which maximises
the conditional likelihood:

``` r
fit_clogit <- clogit(y ~ landuse2 + landuse3 + landuse5 + landuse8 + dist + strata(step), data = fisher)
data.frame(clogit = coef(fit_clogit), clogit_se = sqrt(diag(vcov(fit_clogit))),
           inla_mean = fit_fixed$summary.fixed$mean, inla_sd = fit_fixed$summary.fixed$sd)
```

                  clogit clogit_se   inla_mean   inla_sd
    landuse2 -0.90667770 0.2770946 -0.92785838 0.2770605
    landuse3 -3.97824493 0.7529845 -4.24941244 0.7520774
    landuse5 -0.01763715 0.1565023 -0.01826115 0.1564949
    landuse8 -1.90647898 0.4474215 -1.97470960 0.4472923
    dist     -1.04527765 0.4303108 -1.06356485 0.4302196

The standard errors and posterior standard deviations agree to two or
three digits. The posterior means lie a little further from zero than
the estimates, most for class 3, with only 3 used locations: its
likelihood is skewed, and INLA’s posterior mean, corrected by
variational Bayes (van Niekerk et al. 2023), follows the long tail. The
estimates are written for the Julia vignette:

``` r
jsonlite::write_json(list(name = I(names(coef(fit_clogit))), estimate = I(unname(coef(fit_clogit))),
                          se = I(unname(sqrt(diag(vcov(fit_clogit)))))),
                     "results_clogit.json", digits = I(17), pretty = TRUE)
```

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
official_fits <- list(fixed = fit_fixed, random = fit, default = fit_default)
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
forked <- with_rinla_fork(function(formulas, fisher, stratum_prior, slope_prior, slopes) {
    for (k in names(formulas)) environment(formulas[[k]]) <- environment()
    list(fits = list(fixed = inla(formulas$fixed, family = "poisson", data = fisher),
                     random = inla(formulas$random, family = "poisson", data = fisher, lincomb = slopes),
                     default = inla(formulas$default, family = "poisson", data = fisher)),
         build = rinla_build())
}, formulas = list(fixed = formula_fixed, random = formula, default = formula_default), fisher = fisher,
   stratum_prior = stratum_prior, slope_prior = slope_prior, slopes = slopes)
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
largest <- function(a, b) {
    if (is.null(a) || nrow(a) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- t(sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
}))
knitr::kable(ifelse(is.na(differences), "", ifelse(differences == 0, "0", sprintf("%.1e", differences))),
             align = "r")
```

|         | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:--------|------------------------:|-------------------:|---------------------:|
| fixed   |                       0 |            1.4e-08 |                      |
| random  |                -2.7e-07 |            2.1e-08 |              5.0e-08 |
| default |                 3.1e-07 |            2.5e-08 |              5.1e-08 |

The differences are tiny, below 1e-7 posterior standard deviations. As
refits with the official program plus one fix show, the fix of the units
of the variational Bayes correction of the means ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
accounts for those of the fixed effects, and the fix of the skewness
correction of the hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
for those of the hyperparameters and the log marginal likelihoods.

## Summary

In this vignette we:

1.  Read the used and available steps of six fishers, and identified
    each stratum by its fisher and step.
2.  Fitted the conditional logistic regression of a step-selection
    function as a Poisson model, with stratum intercepts of fixed, huge
    variance.
3.  Added random slopes of the distance for the fishers, under a PC
    prior, and derived each fisher’s slope by linear combinations.
4.  Summarised the land use by relative selection strengths, and saw how
    random slopes and the prior of their standard deviation change the
    uncertainty of the population’s slope.
5.  Checked the Poisson model against survival’s conditional logistic
    regression.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-baker1994multinomial" class="csl-entry">

Baker, Stuart G. 1994. “The Multinomial-Poisson Transformation.” *The
Statistician* 43 (4): 495–504. <https://doi.org/10.2307/2348134>.

</div>

<div id="ref-lapoint2013animal" class="csl-entry">

LaPoint, Scott, Paul Gallery, Martin Wikelski, and Roland Kays. 2013.
“Animal Behavior, Cost-Based Corridor Models, and Real Corridors.”
*Landscape Ecology* 28 (8): 1615–30.
<https://doi.org/10.1007/s10980-013-9910-0>.

</div>

<div id="ref-muff2020accounting" class="csl-entry">

Muff, Stefanie, Johannes Signer, and John Fieberg. 2020. “Accounting for
Individual-Specific Variation in Habitat-Selection Studies: Efficient
Estimation of Mixed-Effects Models Using Bayesian or Frequentist
Computation.” *Journal of Animal Ecology* 89 (1): 80–92.
<https://doi.org/10.1111/1365-2656.13087>.

</div>

<div id="ref-muff2022conditional" class="csl-entry">

Muff, Stefanie, Johannes Signer, and John Fieberg. 2022. *Conditional
Logistic Regression Model*. R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/conditional_logit.Rmd>.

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

<div id="ref-therneau2026survival" class="csl-entry">

Therneau, Terry M. 2026. *Survival: Survival Analysis*.
<https://CRAN.R-project.org/package=survival>.

</div>

<div id="ref-therneau2000modeling" class="csl-entry">

Therneau, Terry M., and Patricia M. Grambsch. 2000. *Modeling Survival
Data: Extending the Cox Model*. Springer New York.
<https://doi.org/10.1007/978-1-4757-3294-8>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
