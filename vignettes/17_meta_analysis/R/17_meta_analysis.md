# Bivariate meta-analysis of diagnostic test accuracy, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Sensitivity and specificity](#sensitivity-and-specificity)
  - [Between-study variation](#between-study-variation)
- [Summary measures](#summary-measures)
- [Separate priors](#separate-priors)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A study of the accuracy of a diagnostic test classifies patients whose
disease status is known, and reports a $2 \times 2$ table: true and
false positives (TP, FP) and true and false negatives (TN, FN). Its
**sensitivity**, $\text{Se} = \text{TP}/(\text{TP} + \text{FN})$, is the
proportion of diseased patients that the test detects, and its
**specificity**, $\text{Sp} = \text{TN}/(\text{TN} + \text{FP})$, the
proportion of the others that it clears. A meta-analysis pools the
studies of a test. Sensitivity and specificity vary from study to study
and are often negatively correlated, as studies that call more patients
positive gain sensitivity and lose specificity, so the **bivariate
model** analyses the pairs jointly (Reitsma et al. 2005). With binomial
likelihoods it is a generalised linear mixed model (Chu and Cole 2006):
for study $i$ of test $t(i)$,

$$\begin{aligned}
\text{TP}_i &\sim \text{Binomial}(\text{TP}_i + \text{FN}_i, \text{Se}_i), &
\operatorname{logit}(\text{Se}_i) &= \beta_{t(i)} + \nu_i, \\
\text{TN}_i &\sim \text{Binomial}(\text{TN}_i + \text{FP}_i, \text{Sp}_i), &
\operatorname{logit}(\text{Sp}_i) &= \alpha_{t(i)} + \mu_i,
\end{aligned}
\qquad
\begin{pmatrix} \nu_i \\ \mu_i \end{pmatrix} \sim N_2(\mathbf{0}, \mathbf{W}^{-1}).$$

| Term | Meaning |
|:---|:---|
| $\beta_t$, $\alpha_t$ | the logit sensitivity and specificity of test $t$ in an average study |
| $\nu_i$, $\mu_i$ | study $i$’s deviations from them |
| $\mathbf{W}^{-1}$ | their covariance matrix: standard deviations $\sigma_\nu$, $\sigma_\mu$ and correlation $\rho$ |

The vignette follows the R-INLA example of Jamil (2025) and the analysis
of Paul et al. (2010), who fitted the bivariate model with INLA and
compared it with MCMC and maximum likelihood. The data are the
meta-analysis of Scheidler et al. (1997). The model is fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and R (R Core
Team 2026), with figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../17_meta_analysis.qmd) fits the same model with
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

Scheidler et al. (1997) pooled studies of three imaging methods for
detecting the spread of cervical cancer to the lymph nodes:
lymphangiography (LAG), computed tomography (CT) and magnetic resonance
imaging (MR). R-INLA’s `BivMetaAnalysis` holds 46 of them, 17 of LAG, 19
of CT and 10 of MR (Paul et al. 2010), which `export_data.R` writes as
one $2 \times 2$ table per study:

``` r
bivmeta <- read.csv("../bivmeta.csv")
head(bivmeta)
```

      study test tp fn  tn fp
    1     1  LAG 19 10  81  1
    2     2  LAG  8  2  13  9
    3     3  LAG 41 12  49  1
    4     4  LAG  5  2  18  1
    5     5  LAG 45 32 165 58
    6     6  LAG  8  2  32  6

``` r
table(bivmeta$test)
```


     CT LAG  MR 
     19  17  10 

Each study’s sensitivity and specificity are a point in **ROC space**,
the sensitivity against the false positive rate $1 - \text{Sp}$
(<a href="#fig-studies" class="quarto-xref">Figure 1</a>). The studies
of each test scatter widely, LAG’s towards higher sensitivity and lower
specificity than CT’s and MR’s.

``` r
bivmeta$test <- factor(bivmeta$test, levels = c("LAG", "CT", "MR"))
ggplot(bivmeta, aes(fp / (tn + fp), tp / (tp + fn))) +
    geom_point() +
    facet_wrap(~ test) +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "1 - specificity", y = "sensitivity") +
    theme_minimal()
```

<div id="fig-studies">

![](17_meta_analysis_files/figure-commonmark/fig-studies-1.svg)

Figure 1: The sensitivity and false positive rate of each study, by
imaging method.

</div>

## The model

Each study contributes two binomial observations, the true positives of
its diseased patients and the true negatives of the others, so the data
for the model have two rows per study: first the 46 rows of the
diseased, then the 46 of the others. The effects $(\nu_i, \mu_i)$ are
R-INLA’s `iid2d` model on a vector of 92, whose first half is the
$\nu_i$ and second half the $\mu_i$: its index `id` runs from 1 to 92.
Six indicators of the test and the measure give each test its own
$\beta_t$ and $\alpha_t$, without an intercept:

``` r
k <- nrow(bivmeta)
long <- data.frame(study = rep(bivmeta$study, 2), test = rep(bivmeta$test, 2),
                   measure = rep(c("se", "sp"), each = k), y = c(bivmeta$tp, bivmeta$tn),
                   n = c(bivmeta$tp + bivmeta$fn, bivmeta$tn + bivmeta$fp), id = 1:(2 * k))
for (test in c("LAG", "CT", "MR")) {
    for (measure in c("se", "sp")) {
        long[[paste0(tolower(test), "_", measure)]] <- as.integer(long$test == test & long$measure == measure)
    }
}
long[c(1, 47), ]
```

       study test measure  y  n id lag_se lag_sp ct_se ct_sp mr_se mr_sp
    1      1  LAG      se 19 29  1      1      0     0     0     0     0
    47     1  LAG      sp 81 82 47      0      1     0     0     0     0

The fixed effects have R-INLA’s default prior, $N(0, 1000)$. As in Jamil
(2025), the precision matrix $\mathbf{W}$ has a Wishart prior,

$$\mathbf{W} \sim \text{Wishart}_2(r, \mathbf{R}^{-1}), \qquad r = 4, \qquad
\mathbf{R} = \begin{pmatrix} 1 & 0.1 \\ 0.1 & 2 \end{pmatrix},$$

with density proportional to
$|\mathbf{W}|^{(r - 3)/2} \exp\{-\operatorname{tr}(\mathbf{R}\mathbf{W})/2\}$.
Its mean is $r\mathbf{R}^{-1}$, and that of the covariance matrix
$\mathbf{W}^{-1}$ is $\mathbf{R}/(r - 3) = \mathbf{R}$: a priori, the
logit sensitivities vary between studies with variance about 1, the
logit specificities with variance about 2, and the two are nearly
uncorrelated. R-INLA reports the posteriors of the two marginal
precisions and of the correlation.

## Fitting the model

`Ntrials` gives the binomial sizes. `config = TRUE` keeps what
`inla.posterior.sample()` needs below.

``` r
wishart <- list(theta1 = list(prior = "wishart2d", param = c(4, 1, 2, 0.1)))
formula <- y ~ -1 + lag_se + ct_se + mr_se + lag_sp + ct_sp + mr_sp +
    f(id, model = "iid2d", n = 2 * k, hyper = wishart)
fit <- inla(formula, family = "binomial", Ntrials = n, data = long, control.compute = list(config = TRUE))
summary(fit)
```

    Time used:
        Pre = 0.742, Running = 0.785, Post = 0.09, Total = 1.62 
    Fixed effects:
             mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    lag_se  0.805 0.257      0.305    0.802      1.320  0.802   0
    ct_se  -0.035 0.253     -0.536   -0.034      0.461 -0.034   0
    mr_se   0.190 0.339     -0.481    0.191      0.859  0.191   0
    lag_sp  1.594 0.230      1.146    1.591      2.056  1.591   0
    ct_sp   2.634 0.259      2.130    2.632      3.149  2.632   0
    mr_sp   3.031 0.342      2.364    3.028      3.713  3.028   0

    Random effects:
      Name    Model
        id IID2D model

    Model hyperparameters:
                                     mean    sd 0.025quant 0.5quant 0.975quant
    Precision for id (component 1)  1.504 0.549      0.706    1.412      2.837
    Precision for id (component 2)  1.594 0.540      0.784    1.511      2.882
    Rho1:2 for id                  -0.437 0.189     -0.753   -0.455     -0.021
                                     mode
    Precision for id (component 1)  1.245
    Precision for id (component 2)  1.359
    Rho1:2 for id                  -0.496

    Marginal log-Likelihood:  -254.61 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Sensitivity and specificity

The fixed effects are the logit sensitivities and specificities of an
average study; through the inverse logit, they are on the probability
scale:

``` r
summaries <- t(sapply(fit$marginals.fixed, function(m) {
    unlist(inla.zmarginal(inla.tmarginal(plogis, m), silent = TRUE)[c("mean", "quant0.025", "quant0.975")])
}))
round(summaries, 3)
```

            mean quant0.025 quant0.975
    lag_se 0.688      0.576      0.789
    ct_se  0.491      0.370      0.613
    mr_se  0.546      0.383      0.702
    lag_sp 0.829      0.759      0.886
    ct_sp  0.931      0.894      0.959
    mr_sp  0.952      0.914      0.976

LAG detects about 69% of the patients whose lymph nodes are affected, CT
about 49% and MR about 55%; LAG clears about 83% of the others, CT about
93% and MR about 95%. LAG is the most sensitive and the least specific.

### Between-study variation

The precisions are those of the logit sensitivities (component 1) and
specificities (component 2):

``` r
fit$summary.hyperpar
```

                                         mean        sd 0.025quant   0.5quant
    Precision for id (component 1)  1.5040316 0.5493697  0.7057296  1.4121551
    Precision for id (component 2)  1.5936185 0.5395497  0.7837721  1.5111456
    Rho1:2 for id                  -0.4372062 0.1889971 -0.7525218 -0.4554021
                                    0.975quant       mode
    Precision for id (component 1)  2.83741949  1.2449531
    Precision for id (component 2)  2.88180416  1.3590616
    Rho1:2 for id                  -0.02101357 -0.4955945

The standard deviations of the studies’ logit sensitivities and
specificities are about 0.8 (with a precision near 1.5), so the studies
differ much more than their sampling errors alone would make them. The
correlation, about -0.44 with a 95% interval from -0.75 to -0.02, is
negative, as expected when studies differ in what they call a positive
result.

## Summary measures

Measures of a test’s accuracy that combine its sensitivity and
specificity are functions of $\beta_t$ and $\alpha_t$ jointly, so their
posteriors need joint samples. The **likelihood ratios** say how much a
result changes the odds of disease: the positive one,
$\text{LR}^+ = \text{Se}/(1 - \text{Sp})$, multiplies them after a
positive result, and the negative one,
$\text{LR}^- = (1 - \text{Se})/\text{Sp}$, after a negative result. The
**diagnostic odds ratio** is their ratio,
$\text{DOR} = \text{LR}^+/\text{LR}^-$. `inla.posterior.sample()` draws
4000 joint samples of the latent field, with seeds for reproducibility
(R’s, for its choice of the hyperparameters’ values, and its own), and
`inla.posterior.sample.eval()` evaluates the fixed effects in each:

``` r
set.seed(1)
samples <- inla.posterior.sample(4000, fit, seed = 1)
effects <- inla.posterior.sample.eval(function(...) c(lag_se, ct_se, mr_se, lag_sp, ct_sp, mr_sp), samples)
se <- plogis(effects[1:3, ])
sp <- plogis(effects[4:6, ])
measures <- list(`LR+` = se / (1 - sp), `LR-` = (1 - se) / sp, DOR = se / (1 - se) * sp / (1 - sp))
summary_rows <- do.call(rbind, lapply(names(measures), function(name) {
    data.frame(measure = name, test = c("LAG", "CT", "MR"), mean = rowMeans(measures[[name]]),
               lower = apply(measures[[name]], 1, quantile, 0.025),
               upper = apply(measures[[name]], 1, quantile, 0.975), row.names = NULL)
}))
knitr::kable(summary_rows, digits = 3)
```

| measure | test |   mean |  lower |  upper |
|:--------|:-----|-------:|-------:|-------:|
| LR+     | LAG  |  4.177 |  2.942 |  6.041 |
| LR+     | CT   |  7.466 |  4.544 | 11.773 |
| LR+     | MR   | 12.352 |  6.348 | 22.395 |
| LR-     | LAG  |  0.376 |  0.260 |  0.499 |
| LR-     | CT   |  0.546 |  0.414 |  0.672 |
| LR-     | MR   |  0.476 |  0.318 |  0.634 |
| DOR     | LAG  | 11.532 |  6.492 | 19.675 |
| DOR     | CT   | 14.018 |  7.280 | 24.542 |
| DOR     | MR   | 27.234 | 11.375 | 55.739 |

A positive LAG result multiplies the odds of affected lymph nodes by
about 4, a positive CT result by about 7.5 and a positive MR result by
about 12; a negative result divides them by about 1.8 to 2.7. MR has the
largest diagnostic odds ratio, about 27, against about 11.5 for LAG and
14 for CT. The samples also give the posterior probabilities that one
test beats another:

``` r
dor <- measures$DOR
c("DOR: MR > LAG" = mean(dor[3, ] > dor[1, ]), "DOR: MR > CT" = mean(dor[3, ] > dor[2, ]),
  "Se: LAG > CT" = mean(se[1, ] > se[2, ]), "Sp: MR > LAG" = mean(sp[3, ] > sp[1, ]))
```

    DOR: MR > LAG  DOR: MR > CT  Se: LAG > CT  Sp: MR > LAG 
          0.94950       0.88275       0.98775       0.99950 

MR is probably the best of the three overall, with posterior
probabilities of about 0.95 and 0.9 that its diagnostic odds ratio
exceeds LAG’s and CT’s, but the evidence is not overwhelming. LAG is
almost certainly more sensitive than CT, and less specific than MR.
Scheidler et al. (1997) concluded that the three perform similarly, with
a trend in favour of MR.

<a href="#fig-summary" class="quarto-xref">Figure 2</a> sets the
**summary point** of each test, its posterior mean sensitivity and false
positive rate, among the studies, with a 95% credible region: the
ellipse that holds 95% of a bivariate normal distribution with the mean
and covariance of the samples of $(\beta_t, \alpha_t)$, mapped from the
logit scale to ROC space.

``` r
angle <- seq(0, 2 * pi, length.out = 200)
radius <- sqrt(-2 * log(0.05))
regions <- do.call(rbind, lapply(1:3, function(t) {
    draws <- cbind(effects[t, ], effects[t + 3, ])
    ellipse <- rep(colMeans(draws), each = length(angle)) +
        radius * cbind(cos(angle), sin(angle)) %*% chol(cov(draws))
    data.frame(test = c("LAG", "CT", "MR")[t], fpr = 1 - plogis(ellipse[, 2]), se = plogis(ellipse[, 1]))
}))
centres <- data.frame(test = c("LAG", "CT", "MR"), fpr = 1 - rowMeans(sp), se = rowMeans(se))
regions$test <- factor(regions$test, levels = c("LAG", "CT", "MR"))
centres$test <- factor(centres$test, levels = c("LAG", "CT", "MR"))
ggplot(bivmeta, aes(fp / (tn + fp), tp / (tp + fn))) +
    geom_point(colour = "grey50") +
    geom_path(aes(fpr, se), data = regions) +
    geom_point(aes(fpr, se), data = centres, shape = 4, size = 3) +
    facet_wrap(~ test) +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "1 - specificity", y = "sensitivity") +
    theme_minimal()
```

<div id="fig-summary">

![](17_meta_analysis_files/figure-commonmark/fig-summary-1.svg)

Figure 2: The studies (points) and the summary point of each test
(cross) with its 95% credible region (ellipse), in ROC space.

</div>

The regions are small against the scatter of the studies: the summary
points are well determined, but a new study of the same test could
report a sensitivity and specificity far from them, as the between-study
standard deviations show.

## Separate priors

Jamil (2025) first fits the model with a prior for each hyperparameter
rather than the Wishart prior: log-gamma priors with shape 0.25 and rate
0.025 for the two log precisions, and a normal prior with mean 0 and
precision 0.4 for the correlation’s internal value,
$\log\{(1 + \rho)/(1 - \rho)\}$, roughly uniform on $\rho$. R-INLA’s
`iid2d` takes only the Wishart prior. Its `2diid` model, which its
documentation calls obsolete, takes these priors, with each study’s two
effects adjacent, at nodes $2i - 1$ and $2i$:

``` r
long$id2 <- c(2 * seq_len(k) - 1, 2 * seq_len(k))
separate <- list(prec1 = list(param = c(0.25, 0.025)), prec2 = list(param = c(0.25, 0.025)),
                 cor = list(param = c(0, 0.4)))
formula_separate <- y ~ -1 + lag_se + ct_se + mr_se + lag_sp + ct_sp + mr_sp +
    f(id2, model = "2diid", n = 2 * k, hyper = separate)
fit_separate <- inla(formula_separate, family = "binomial", Ntrials = n, data = long)
fit_separate$summary.hyperpar
```

                                               mean        sd 0.025quant  0.5quant
    Precision for id2 (first component)   1.3573647 0.5126137  0.6230356  1.268532
    Precision for id2 (second component)  1.6493635 0.6105523  0.7650332  1.546432
    Rho for id2                          -0.4287764 0.1918916 -0.7496194 -0.446979
                                           0.975quant       mode
    Precision for id2 (first component)   2.609990485  1.1081748
    Precision for id2 (second component)  3.133153367  1.3595009
    Rho for id2                          -0.007136918 -0.4872677

The precisions, with posterior means of about 1.36 and 1.65, and the
correlation, about -0.43 with a 95% interval from -0.75 to -0.01, are
close to their posteriors under the Wishart prior, and the sensitivities
and specificities hardly move: with 46 studies, the data outweigh either
prior.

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
official_fits <- list(bivmeta = fit, separate = fit_separate)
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
forked <- with_rinla_fork(function(formula, formula_separate, long, wishart, separate, k) {
    environment(formula) <- environment()
    environment(formula_separate) <- environment()
    fits <- list(bivmeta = inla(formula, family = "binomial", Ntrials = n, data = long,
                                control.compute = list(config = TRUE)),
                 separate = inla(formula_separate, family = "binomial", Ntrials = n, data = long))
    list(fits = fits, build = rinla_build())
}, formula = formula, formula_separate = formula_separate, long = long, wishart = wishart, separate = separate, k = k)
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
differences <- t(sapply(names(official_fits), function(name) {
    a <- official_fits[[name]]
    b <- forked$fits[[name]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
}))
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|          | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:---------|------------------------:|-------------------:|---------------------:|
| bivmeta  |                 4.6e-08 |            7.9e-08 |              1.4e-06 |
| separate |                 3.0e-07 |            4.5e-07 |              1.7e-05 |

The differences are tiny, at most 2e-5 posterior standard deviations. As
refits with the official program plus one fix show, they come from the
fix of the skewness correction of the hyperparameters’ standard
deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which alone leaves differences below 1e-8.

## Summary

In this vignette we:

1.  Read 46 studies of three imaging tests as $2 \times 2$ tables, and
    drew them in ROC space.
2.  Fitted the bivariate binomial model of sensitivity and specificity,
    with correlated study effects (`iid2d`) under a Wishart prior and a
    sensitivity and specificity for each test.
3.  Summarised each test’s sensitivity and specificity, and the
    between-study standard deviations and correlation.
4.  Derived likelihood ratios, diagnostic odds ratios, comparisons of
    the tests and credible regions of their summary points from joint
    posterior samples.
5.  Fitted the model with a prior for each hyperparameter, as R-INLA’s
    `2diid`.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-chu2006bivariate" class="csl-entry">

Chu, Haitao, and Stephen R. Cole. 2006. “Bivariate Meta-Analysis of
Sensitivity and Specificity with Sparse Data: A Generalized Linear Mixed
Model Approach.” *Journal of Clinical Epidemiology* 59 (12): 1331–32.
<https://doi.org/10.1016/j.jclinepi.2006.06.011>.

</div>

<div id="ref-jamil2025bivariate" class="csl-entry">

Jamil, Haziq. 2025. *Bivariate Meta-Analysis of Sensitivity and
Specificity*. R-INLA examples.
<https://www.r-inla.org/examples/bivariate-meta/bivariate-meta/bivmeta.html>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-paul2010bayesian" class="csl-entry">

Paul, M., A. Riebler, L. M. Bachmann, H. Rue, and L. Held. 2010.
“Bayesian Bivariate Meta-Analysis of Diagnostic Test Studies Using
Integrated Nested Laplace Approximations.” *Statistics in Medicine* 29
(12): 1325–39. <https://doi.org/10.1002/sim.3858>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-reitsma2005bivariate" class="csl-entry">

Reitsma, Johannes B., Afina S. Glas, Anne W. S. Rutjes, Rob J. P. M.
Scholten, Patrick M. Bossuyt, and Aeilko H. Zwinderman. 2005. “Bivariate
Analysis of Sensitivity and Specificity Produces Informative Summary
Measures in Diagnostic Reviews.” *Journal of Clinical Epidemiology* 58
(10): 982–90. <https://doi.org/10.1016/j.jclinepi.2005.02.022>.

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

<div id="ref-scheidler1997radiological" class="csl-entry">

Scheidler, Juergen, H. Hricak, K. K. Yu, L. Subak, and M. R. Segal.
1997. “Radiological Evaluation of Lymph Node Metastases in Patients with
Cervical Cancer: A Meta-Analysis.” *JAMA* 278 (13): 1096–101.
<https://doi.org/10.1001/jama.1997.03550130070040>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
