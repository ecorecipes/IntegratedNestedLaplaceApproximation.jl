# Quantile regression for counts with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [Quantiles and means](#quantiles-and-means)
- [Exceedance probabilities](#exceedance-probabilities)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A regression for counts usually models their mean. **Quantile
regression** models a quantile instead, to ask how the covariates act at
the low or the high end of the distribution. For counts that are
Poisson, Padellini and Rue (2018) keep the Poisson likelihood but link
the linear predictor to its $\alpha$-quantile: for district $i$ with
expected count $E_i$,

$$y_i \sim \text{Poisson}(\lambda_i), \qquad
Q_\alpha(y_i) = E_i \exp(\eta_i), \qquad
\eta_i = \beta_0 + \beta_1 \text{AFF}_i + b_i,$$

where $Q_\alpha$ is the $\alpha$-quantile of the continuous extension of
the Poisson distribution,
$P(Y \le y) = \Gamma(y + 1, \lambda)/\Gamma(y + 1)$, which ties each
quantile to one mean $\lambda_i$. The effect $b$ is a BYM2 spatial
effect (Riebler et al. 2016), and the exceedance probabilities
$P(\exp(\eta_i) > 1 \mid y)$ flag the districts whose risk at level
$\alpha$ probably exceeds the expected.

| Term | Meaning |
|:---|:---|
| $y_i$, $E_i$ | the observed and expected cases of lip cancer in district $i$ |
| $\lambda_i$ | the Poisson mean of district $i$ |
| $Q_\alpha(y_i)$ | its $\alpha$-quantile, which the predictor models |
| $\exp(\eta_i)$ | the relative risk of district $i$ at level $\alpha$ |
| $\beta_1$ | the effect of the proportion of the workforce in agriculture, fishing and forestry, AFF |
| $b_i$ | a BYM2 effect: a scaled intrinsic CAR effect mixed with independent noise |

The vignette follows the INLA-quantreg tutorial of Padellini and Rue
(2018), on the lip cancer data of Scotland (Clayton and Kaldor 1987;
Breslow and Clayton 1993). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al.
2017, 2026; van Niekerk et al. 2023) and R (R Core Team 2026), with
figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../23_quantile_regression.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(Matrix)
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

R-INLA’s `Scotland` holds the numbers of lip cancer cases among males
(`Counts`) in the 56 districts of Scotland in 1975–1980, the expected
counts (`E`), and the percentage of the workforce in agriculture,
fishing and forestry (`X`) (Clayton and Kaldor 1987). As in the
tutorial, the covariate is the proportion `AFF`. The vignettes’
`export_data.R` writes the data and the graph of neighbouring districts,
as its edges $i < j$:

``` r
scotland <- read.csv("../scotland.csv")
scotland$AFF <- scotland$X / 100
edges <- read.csv("../scotland_graph.csv")
n <- nrow(scotland)
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(n, n))
c(districts = n, pairs = nrow(edges), cases = sum(scotland$Counts))
```

    districts     pairs     cases 
           56       132       536 

``` r
ggplot(scotland, aes(AFF, Counts / E)) +
    geom_point() +
    labs(x = "AFF", y = "observed / expected") +
    theme_minimal()
```

<div id="fig-smr">

![](23_quantile_regression_files/figure-commonmark/fig-smr-1.svg)

Figure 1: Standardised incidence ratios of the districts against the
proportion of the workforce in agriculture, fishing and forestry.

</div>

## The model

The BYM2 effect has R-INLA’s default priors, penalised complexity (PC)
priors on its precision and on the proportion $\phi$ of its variance
that is spatial. The same formula serves the mean and the quantiles: the
quantile link
(`control.link = list(model = "quantile", quantile = alpha)`) changes
only what the predictor models. The expected counts enter as the offset
$\log E_i$, as in the tutorial, so that $\exp(\eta_i)$ is a relative
risk.

``` r
formula <- Counts ~ AFF + f(Region, model = "bym2", graph = W, scale.model = TRUE)
fit_model <- function(alpha = NULL) {
    family <- if (is.null(alpha)) list() else list(control.link = list(model = "quantile", quantile = alpha))
    inla(formula, family = "poisson", offset = log(E), data = scotland, control.family = family,
         control.predictor = list(compute = TRUE),
         control.compute = list(dic = TRUE, waic = TRUE, return.marginals.predictor = TRUE))
}
```

## Fitting the model

The mean regression, and quantile regressions for the three quartiles:

``` r
fits <- list(mean = fit_model(), q25 = fit_model(0.25), q50 = fit_model(0.5), q75 = fit_model(0.75))
```

## Results

### Fixed effects

``` r
fits$q50$summary.fixed
```

                     mean       sd 0.025quant   0.5quant 0.975quant       mode
    (Intercept) -0.216010 0.120514 -0.4546134 -0.2154044 0.01898929 -0.2154551
    AFF          2.700733 1.238368  0.2470750  2.7080861 5.11346691  2.7082808
                         kld
    (Intercept) 1.461029e-08
    AFF         1.653540e-08

The effect of AFF in each model:

``` r
aff <- do.call(rbind, lapply(fits, function(f) f$summary.fixed["AFF", c("mean", "sd", "0.025quant", "0.975quant")]))
aff
```

             mean       sd 0.025quant 0.975quant
    mean 2.717902 1.161011  0.4197959   4.981841
    q25  2.651344 1.389864 -0.1048202   5.357875
    q50  2.700733 1.238368  0.2470750   5.113467
    q75  2.723268 1.137359  0.4721558   4.941475

``` r
aff$model <- factor(c("mean", "Q 0.25", "Q 0.5", "Q 0.75"), levels = c("mean", "Q 0.25", "Q 0.5", "Q 0.75"))
ggplot(aff, aes(model, mean)) +
    geom_pointrange(aes(ymin = `0.025quant`, ymax = `0.975quant`)) +
    labs(x = NULL, y = "effect of AFF") +
    theme_minimal()
```

<div id="fig-aff">

![](23_quantile_regression_files/figure-commonmark/fig-aff-1.svg)

Figure 2: Effect of the proportion of the workforce in agriculture,
fishing and forestry on the mean and on the quartiles of the counts:
posterior mean and 95% credible interval.

</div>

The effect of AFF is about the same, 2.7 on the log scale, for the mean
and for the three quartiles: a district with a tenth more of its
workforce in agriculture, fishing and forestry has a risk about 30%
higher, at every level of the distribution. The interval of the first
quartile is the widest, and the only one that includes 0.

### Hyperparameters

``` r
fits$q50$summary.hyperpar
```

                              mean         sd 0.025quant  0.5quant 0.975quant
    Precision for Region 4.5608738 1.43726220   2.366288 4.3523356  7.9646898
    Phi for Region       0.9253247 0.07912654   0.704857 0.9528108  0.9971809
                              mode
    Precision for Region 3.9644212
    Phi for Region       0.9938485

``` r
data.frame(model = names(fits), DIC = sapply(fits, function(f) f$dic$dic),
           WAIC = sapply(fits, function(f) f$waic$waic), row.names = NULL)
```

      model      DIC     WAIC
    1  mean 287.5449 281.7370
    2   q25 293.1195 288.1971
    3   q50 288.8941 283.3576
    4   q75 288.0129 282.1671

Most of the variation of the BYM2 effect is spatial: the posterior mean
of $\phi$ is about 0.93. The four models’ DIC and WAIC are within about
6 of each other; the mean regression’s are the smallest, and the first
quartile’s the largest.

### Quantiles and means

Under the quantile link, the linear predictor is the logarithm of the
quantile, and the fitted values are the Poisson means $\lambda_i$.
`inla.link.invqpoisson` maps one to the other: the mean whose
$\alpha$-quantile is $\exp(\eta)$, the $(1 - \alpha)$-quantile of a
gamma distribution with shape $\exp(\eta) + 1$. The map is monotone, so
it takes the posterior median of the predictor to that of the mean:

``` r
median_q50 <- data.frame(Counts = scotland$Counts, quantile = exp(fits$q50$summary.linear.predictor$`0.5quant`),
                         mean = fits$q50$summary.fitted.values$`0.5quant`,
                         invqpoisson = inla.link.invqpoisson(fits$q50$summary.linear.predictor$`0.5quant`,
                                                             quantile = 0.5))
head(median_q50, 4)
```

      Counts  quantile      mean invqpoisson
    1      9  4.519694  5.190179    5.190179
    2     39 35.341056 36.008271   36.008271
    3     11  8.473661  9.142494    9.142494
    4      9  8.235210  8.904101    8.904101

``` r
max(abs(median_q50$invqpoisson / median_q50$mean - 1))
```

    [1] 3.330669e-15

In every district the median of the continuous extension is about two
thirds below the Poisson mean, and the mapped medians reproduce the
fitted values to rounding.

## Exceedance probabilities

A district is at high risk if its relative risk at level $\alpha$
probably exceeds 1, that is, if
$P(\eta_i > \log E_i \mid y) = 1 - F_{\eta_i}(\log E_i)$ is large, from
the marginal of the linear predictor, which includes the offset:

``` r
exceedance <- function(fit) {
    sapply(seq_len(n), function(i) 1 - inla.pmarginal(log(scotland$E[i]), fit$marginals.linear.predictor[[i]]))
}
probabilities <- sapply(fits, exceedance)
colSums(probabilities > 0.95)
```

    mean  q25  q50  q75 
      19   12   17   22 

``` r
by_quartile <- data.frame(mean = rep(probabilities[, "mean"], 3), quantile = c(probabilities[, -1]),
                          model = rep(c("Q 0.25", "Q 0.5", "Q 0.75"), each = n))
ggplot(by_quartile, aes(mean, quantile, shape = model)) +
    geom_abline(colour = "grey60") +
    geom_hline(yintercept = 0.95, linetype = "dashed") +
    geom_vline(xintercept = 0.95, linetype = "dashed") +
    geom_point() +
    scale_shape_manual(values = c(1, 2, 3)) +
    labs(x = "mean regression", y = "quantile regression", shape = NULL) +
    theme_minimal()
```

<div id="fig-exceedance">

![](23_quantile_regression_files/figure-commonmark/fig-exceedance-1.svg)

Figure 3: Exceedance probabilities of the quartile models against those
of the mean model, with the 0.95 thresholds.

</div>

The mean regression flags 19 of the 56 districts as at high risk, with
exceedance probabilities above 0.95; the regressions of the first,
second and third quartiles flag 12, 17 and 22. The higher the quantile,
the higher the probabilities: a district’s counts exceed its expected
count more readily at their upper quartile than at their lower one.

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
write_rinla_results(fits, "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(scotland, W) {
    formula <- Counts ~ AFF + f(Region, model = "bym2", graph = W, scale.model = TRUE)
    fit_model <- function(alpha = NULL) {
        family <- if (is.null(alpha)) list() else list(control.link = list(model = "quantile", quantile = alpha))
        inla(formula, family = "poisson", offset = log(E), data = scotland, control.family = family,
             control.predictor = list(compute = TRUE),
             control.compute = list(dic = TRUE, waic = TRUE, return.marginals.predictor = TRUE))
    }
    fits <- list(mean = fit_model(), q25 = fit_model(0.25), q50 = fit_model(0.5), q75 = fit_model(0.75))
    list(fits = fits, build = rinla_build())
}, scotland = scotland, W = W)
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
differences <- sapply(names(fits), function(k) {
    a <- fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         |    mean |     q25 |     q50 |     q75 |
|:------------------------|--------:|--------:|--------:|--------:|
| log marginal likelihood | 5.1e+01 | 5.1e+01 | 5.1e+01 | 5.1e+01 |
| fixed effects (sd)      | 9.0e-07 | 1.4e-05 | 6.4e-06 | 1.6e-04 |
| hyperparameters (sd)    | 3.5e-05 | 1.6e-05 | 1.4e-04 | 6.6e-04 |

The official build’s log marginal likelihoods are about 50.5 higher: its
normalising constant of the BYM2 model omits the term
$(n - 1)\log(1/\sqrt{2\pi})$ of its structured component, 50.54 for the
56 districts ([R-INLA bug
036](https://github.com/ecorecipes/r-inla/tree/fix/036-bym2-rw2diid-normalising-constant)).
The term does not depend on the hyperparameters, so it does not change
the posterior, but R-INLA’s optimiser compares values that differ by it,
rounded differently, and stops at another point within its tolerance:
the official fits differ from the forked ones by up to 7e-4 posterior
standard deviations, most for the third quartile. Refits with the
official program plus one other fix show that those of the skewness
correction of the hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
and of the units of the variational Bayes correction of the means (van
Niekerk and Rue 2024) ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
change only the last digits.

## Summary

In this vignette we:

1.  Read the lip cancer counts of the districts of Scotland and their
    graph of neighbours.
2.  Fitted a BYM2 model to the mean of the counts and, through the
    quantile link, to their quartiles.
3.  Compared the effect of the proportion of agricultural workers on the
    mean and on the quartiles.
4.  Mapped the linear predictor, the logarithm of a quantile, to the
    Poisson mean with `inla.link.invqpoisson`.
5.  Computed exceedance probabilities from the marginals of the linear
    predictor, and compared the districts flagged by each model.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-breslow1993approximate" class="csl-entry">

Breslow, N. E., and D. G. Clayton. 1993. “Approximate Inference in
Generalized Linear Mixed Models.” *Journal of the American Statistical
Association* 88 (421): 9–25.
<https://doi.org/10.1080/01621459.1993.10594284>.

</div>

<div id="ref-clayton1987empirical" class="csl-entry">

Clayton, David, and John Kaldor. 1987. “Empirical Bayes Estimates of
Age-Standardized Relative Risks for Use in Disease Mapping.”
*Biometrics* 43 (3): 671–81. <https://doi.org/10.2307/2532003>.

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

<div id="ref-padellini2018model" class="csl-entry">

Padellini, Tullia, and Håvard Rue. 2018. *Model-Aware Quantile
Regression for Discrete Data*. arXiv preprint arXiv:1804.03714.
<https://doi.org/10.48550/arXiv.1804.03714>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-riebler2016intuitive" class="csl-entry">

Riebler, Andrea, Sigrunn H Sørbye, Daniel Simpson, and Håvard Rue. 2016.
“An Intuitive Bayesian Spatial Model for Disease Mapping That Accounts
for Scaling.” *Statistical Methods in Medical Research* 25 (4): 1145–65.
<https://doi.org/10.1177/0962280216660421>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
