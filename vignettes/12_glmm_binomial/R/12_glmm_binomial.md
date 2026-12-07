# A binomial GLMM with overdispersion in R-INLA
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
- [A penalised complexity prior](#a-penalised-complexity-prior)
- [Odds ratios](#odds-ratios)
- [The beta-binomial model](#the-beta-binomial-model)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Binomial proportions often vary more than the binomial distribution
allows: the units on which they are measured differ in ways the
covariates do not capture. This **overdispersion**, or extra-binomial
variation, makes a plain logistic regression overconfident. Two common
remedies are a random effect of the unit on the logit scale, which makes
a **generalised linear mixed model** (GLMM), and a beta-binomial
likelihood, in which the probability itself varies from unit to unit
(Crowder 1978).

The classic example is Crowder’s germination experiment: seeds of two
varieties germinating on two root extracts, on 21 plates. With $r_i$ of
$n_i$ seeds germinating on plate $i$, the GLMM is

$$r_i \sim \text{Binomial}(n_i, p_i), \qquad
\operatorname{logit}(p_i) = \beta_0 + \beta_1 x_{1i} + \beta_2 x_{2i}
+ \beta_{12} x_{1i} x_{2i} + u_i, \qquad
u_i \sim N(0, \tau^{-1}),$$

where $x_{1i}$ and $x_{2i}$ code the seed and the extract, and the plate
effect $u_i$ has standard deviation $\sigma = \tau^{-1/2}$.

| Term | Meaning |
|:---|:---|
| $\beta_0$ | log-odds of germination for seed 0 on extract 0 |
| $\beta_1$, $\beta_2$ | log odds ratios of seed 1 and of extract 1 |
| $\beta_{12}$ | interaction: how the effect of the extract differs between the seeds |
| $\sigma$ | standard deviation of the plate effects: the overdispersion |

This vignette follows the “Seeds” example of the BUGS examples (Lunn et
al. 2000), which Breslow and Clayton (1993) analysed by penalised
quasi-likelihood and Fong et al. (2010) revisited with INLA. It fits the
model with integrated nested Laplace approximations (INLA, Rue et al.
2009) in R-INLA (Rue et al. 2026), an R (R Core Team 2026) package, and
draws the figures with ggplot2 (Wickham 2016). The [Julia
vignette](../12_glmm_binomial.qmd) fits the same models with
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

The data are Crowder’s (Crowder 1978, table 3), as in the BUGS examples:
on each of 21 plates, the number of seeds, `n`, and the number that
germinated, `r`. The seeds are of two varieties of the parasitic plant
*Orobanche aegyptiaca*, 75 (`x1 = 0`) and 73 (`x1 = 1`), and the plates
hold an extract of the roots of bean (`x2 = 0`) or cucumber (`x2 = 1`):

``` r
seeds <- read.csv("../seeds.csv")
seeds$proportion <- seeds$r / seeds$n
head(seeds)
```

       r  n x1 x2 plate proportion
    1 10 39  0  0     1  0.2564103
    2 23 62  0  0     2  0.3709677
    3 23 81  0  0     3  0.2839506
    4 26 51  0  0     4  0.5098039
    5 17 39  0  0     5  0.4358974
    6  5  6  0  1     6  0.8333333

The proportions germinating differ between the four combinations of seed
and extract, and also between plates with the same combination, which is
the overdispersion:

``` r
seeds$group <- paste0("seed ", seeds$x1, ", extract ", seeds$x2)
ggplot(seeds, aes(group, proportion)) +
    geom_point(aes(size = n), alpha = 0.6) +
    scale_size_area(guide = "none") +
    labs(x = "seed and extract", y = "proportion germinating") +
    theme_minimal()
```

<div id="fig-seeds">

![](12_glmm_binomial_files/figure-commonmark/fig-seeds-1.svg)

Figure 1: Proportion of seeds germinating on each plate, by seed and
root extract, with points sized by the number of seeds.

</div>

## The model

The model above has an intercept, the two main effects and their
interaction as fixed effects, and an iid random effect of the plate. The
fixed effects have vague Gaussian priors, and the precision $\tau$ of
the plate effects the default log-gamma prior: a gamma prior with shape
1 and rate $5 \times 10^{-5}$ on $\tau$. In the formula, `x1 * x2`
expands to both main effects and their interaction:

``` r
formula <- r ~ x1 * x2 + f(plate, model = "iid")
```

## Fitting the model

``` r
fit <- inla(formula, family = "binomial", data = seeds, Ntrials = n,
            control.predictor = list(compute = TRUE),
            control.compute = list(dic = TRUE, waic = TRUE))
summary(fit)
```

    Time used:
        Pre = 1.17, Running = 0.804, Post = 0.0392, Total = 2.01 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -0.560 0.126     -0.808   -0.560     -0.313 -0.560   0
    x1           0.144 0.223     -0.294    0.144      0.582  0.144   0
    x2           1.323 0.178      0.974    1.323      1.672  1.323   0
    x1:x2       -0.779 0.307     -1.380   -0.779     -0.177 -0.779   0

    Random effects:
      Name    Model
        plate IID model

    Model hyperparameters:
                            mean       sd 0.025quant 0.5quant 0.975quant   mode
    Precision for plate 19653.75 19894.73     496.96 13604.37   73636.95 176.45

    Deviance Information Criterion (DIC) ...............: 117.69
    Deviance Information Criterion (DIC, saturated) ....: 41.10
    Effective number of parameters .....................: 3.96

    Watanabe-Akaike information criterion (WAIC) ...: 121.85
    Effective number of parameters .................: 6.79

    Marginal log-Likelihood:  -72.08 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects

``` r
fit$summary.fixed
```

                      mean        sd 0.025quant   0.5quant 0.975quant       mode
    (Intercept) -0.5601515 0.1262569 -0.8077250 -0.5601541 -0.3125630 -0.5601540
    x1           0.1442103 0.2234559 -0.2939836  0.1442157  0.5823730  0.1442156
    x2           1.3231031 0.1778070  0.9744373  1.3231026  1.6717720  1.3231026
    x1:x2       -0.7787501 0.3068549 -1.3804733 -0.7787481 -0.1770383 -0.7787482
                         kld
    (Intercept) 4.305756e-11
    x1          4.886380e-11
    x2          4.232219e-11
    x1:x2       4.796404e-11

The effects are on the log-odds scale. On bean, the two seeds germinate
about equally well ($\beta_1$ is close to 0); the cucumber extract
raises the odds of germination of seed 75 several-fold ($\beta_2$); and
the negative interaction $\beta_{12}$ says that it helps seed 73 less.

### Hyperparameters

``` r
fit$summary.hyperpar
```

                            mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for plate 19653.75 19894.73   496.9557 13604.37   73636.95 176.4504

The standard deviation of the plate effects, $\sigma = \tau^{-1/2}$, is
the size of the overdispersion on the logit scale:

``` r
sigma_default <- inla.tmarginal(function(t) 1 / sqrt(t), fit$marginals.hyperpar[["Precision for plate"]])
inla.zmarginal(sigma_default)
```

    Mean            0.0120725 
    Stdev           0.0109768 
    Quantile  0.025 0.00367023 
    Quantile  0.25  0.00601835 
    Quantile  0.5   0.0085524 
    Quantile  0.75  0.0134077 
    Quantile  0.975 0.0459798 

Under the default prior, the posterior median of the precision of the
plate effects is about 14,000, and their standard deviation is about
0.01, with a 97.5% quantile below 0.05: the model has all but removed
the plate effects. The default prior is the reason. A gamma prior with
shape 1 and rate $5 \times 10^{-5}$ on $\tau$ has mean 20,000, and puts
98% of its mass on standard deviations below 0.05. With 21 plates the
data say little about $\sigma$, and do not overcome the prior.

### Random effects

The plate effects, with the plates’ observed proportions:

``` r
plates <- fit$summary.random$plate
data.frame(plate = plates$ID, proportion = seeds$proportion, mean = plates$mean, sd = plates$sd)
```

       plate proportion          mean         sd
    1      1  0.2564103 -7.411994e-04 0.01321345
    2      2  0.3709677  7.302260e-05 0.01306295
    3      3  0.2839506 -1.140311e-03 0.01332232
    4      4  0.5098039  1.321586e-03 0.01344532
    5      5  0.4358974  4.908584e-04 0.01314205
    6      6  0.8333333  1.610713e-04 0.01314557
    7      7  0.7162162  4.465815e-04 0.01309856
    8      8  0.7638889  1.042922e-03 0.01328925
    9      9  0.6274510 -4.824634e-04 0.01312989
    10    10  0.5822785 -1.386721e-03 0.01345200
    11    11  0.7692308  2.013262e-04 0.01313733
    12    12  0.5000000  2.876033e-04 0.01314239
    13    13  0.3333333 -3.410059e-04 0.01313235
    14    14  0.2857143 -5.543172e-04 0.01317834
    15    15  0.5111111  8.971916e-04 0.01327537
    16    16  0.0000000 -2.818315e-04 0.01316141
    17    17  0.2500000 -5.985870e-04 0.01321152
    18    18  0.5365854  3.696042e-05 0.01309199
    19    19  0.5000000 -1.652519e-04 0.01310811
    20    20  0.6274510  8.607999e-04 0.01325159
    21    21  0.4285714 -1.271559e-04 0.01313996

Accordingly, the plate effects are all within a few thousandths of zero.

### Fitted values

The fitted values are the plates’ probabilities of germination:

``` r
data.frame(plate = seeds$plate, n = seeds$n, observed = seeds$proportion,
           fitted = fit$summary.fitted.values$mean)
```

       plate  n  observed    fitted
    1      1 39 0.2564103 0.3638503
    2      2 62 0.3709677 0.3640170
    3      3 81 0.2839506 0.3637675
    4      4 51 0.5098039 0.3642709
    5      5 39 0.4358974 0.3641039
    6      6  6 0.8333333 0.6813913
    7      7 74 0.7162162 0.6814501
    8      8 72 0.7638889 0.6815636
    9      9 51 0.6274510 0.6812686
    10    10 79 0.5822785 0.6810984
    11    11 13 0.7692308 0.6813994
    12    12 16 0.5000000 0.3983978
    13    13 30 0.3333333 0.3982631
    14    14 28 0.2857143 0.3982182
    15    15 45 0.5111111 0.3985245
    16    16  4 0.0000000 0.3982777
    17    17 12 0.2500000 0.5317379
    18    18 41 0.5365854 0.5318781
    19    19 30 0.5000000 0.5318331
    20    20 51 0.6274510 0.5320596
    21    21  7 0.4285714 0.5318415

and the fitted probabilities are, to three digits, those of the four
groups of plates: 0.364 for seed 75 on bean, 0.681 for seed 75 on
cucumber, 0.398 for seed 73 on bean and 0.532 for seed 73 on cucumber.

## A penalised complexity prior

A penalised complexity (PC) prior (Simpson et al. 2017) is set on the
standard deviation instead, by a statement such as
$P(\sigma > 1) = 0.01$: the standard deviation of the plate effects on
the log-odds scale is unlikely to exceed 1. The PC prior also shrinks
towards no overdispersion, $\sigma = 0$, but only as far as the data
allow:

``` r
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
formula_pc <- r ~ x1 * x2 + f(plate, model = "iid", hyper = pc)
fit_pc <- inla(formula_pc, family = "binomial", data = seeds, Ntrials = n,
               control.predictor = list(compute = TRUE),
               control.compute = list(dic = TRUE, waic = TRUE))
sigma_pc <- inla.tmarginal(function(t) 1 / sqrt(t), fit_pc$marginals.hyperpar[["Precision for plate"]])
inla.zmarginal(sigma_pc)
```

    Mean            0.27189 
    Stdev           0.120037 
    Quantile  0.025 0.0692812 
    Quantile  0.25  0.184773 
    Quantile  0.5   0.263326 
    Quantile  0.75  0.346758 
    Quantile  0.975 0.534321 

``` r
grid <- seq(0.001, 0.8, length.out = 300)
cdfs <- rbind(data.frame(x = grid, y = inla.pmarginal(grid, sigma_pc), prior = "PC prior"),
              data.frame(x = grid, y = inla.pmarginal(grid, sigma_default), prior = "default prior"))
ggplot(cdfs, aes(x, y, linetype = prior)) +
    geom_line(linewidth = 1) +
    labs(x = expression(sigma), y = expression("posterior probability of " * sigma * " or less"),
         linetype = NULL) +
    theme_minimal()
```

<div id="fig-sigma">

![](12_glmm_binomial_files/figure-commonmark/fig-sigma-1.svg)

Figure 2: Posterior distribution functions of the standard deviation
$\sigma$ of the plate effects under the default and the PC prior.

</div>

The two posteriors differ completely. Under the default prior almost all
the posterior probability is on standard deviations below 0.05; under
the PC prior the standard deviation of the plate effects is about 0.26
(the posterior median), with a 95% credible interval from 0.07 to 0.53.
With the overdispersion in the model, the fixed effects are less
certain: their posterior standard deviations are 40% to 50% larger than
under the default prior:

``` r
fit_pc$summary.fixed
```

                       mean        sd 0.025quant    0.5quant   0.975quant
    (Intercept) -0.55066501 0.1895435 -0.9276183 -0.55100697 -0.172096068
    x1           0.08250181 0.3083003 -0.5439894  0.08779648  0.678005493
    x2           1.35213899 0.2690861  0.8285891  1.34784231  1.901235743
    x1:x2       -0.82516949 0.4280059 -1.6890033 -0.82015426  0.009073196
                       mode          kld
    (Intercept) -0.55105295 6.284605e-08
    x1           0.08741256 2.294618e-08
    x2           1.34833244 8.138094e-08
    x1:x2       -0.82056784 1.075368e-08

With the PC prior, the fitted probabilities lie between each plate’s
observed proportion and the fitted proportion of its group, closest to
the observed one for the plates with many seeds:

``` r
data.frame(plate = seeds$plate, n = seeds$n, observed = seeds$proportion,
           default = fit$summary.fitted.values$mean, pc = fit_pc$summary.fitted.values$mean)
```

       plate  n  observed   default        pc
    1      1 39 0.2564103 0.3638503 0.3240253
    2      2 62 0.3709677 0.3640170 0.3687895
    3      3 81 0.2839506 0.3637675 0.3218228
    4      4 51 0.5098039 0.3642709 0.4322744
    5      5 39 0.4358974 0.3641039 0.3945237
    6      6  6 0.8333333 0.6813913 0.7003436
    7      7 74 0.7162162 0.6814501 0.7017692
    8      8 72 0.7638889 0.6815636 0.7252258
    9      9 51 0.6274510 0.6812686 0.6606644
    10    10 79 0.5822785 0.6810984 0.6308425
    11    11 13 0.7692308 0.6813994 0.7015049
    12    12 16 0.5000000 0.3983978 0.4148878
    13    13 30 0.3333333 0.3982631 0.3697552
    14    14 28 0.2857143 0.3982182 0.3549505
    15    15 45 0.5111111 0.3985245 0.4419767
    16    16  4 0.0000000 0.3982777 0.3599569
    17    17 12 0.2500000 0.5317379 0.4638970
    18    18 41 0.5365854 0.5318781 0.5257043
    19    19 30 0.5000000 0.5318331 0.5111097
    20    20 51 0.6274510 0.5320596 0.5689359
    21    21  7 0.4285714 0.5318415 0.5042837

## Odds ratios

Odds ratios are the exponentials of the log odds ratios, and
`inla.tmarginal()` gives their posterior marginals. For seed 75, the
odds ratio of the cucumber extract against bean is $\exp(\beta_2)$; that
of seed 73 against seed 75, on bean, is $\exp(\beta_1)$. Those of the
fit with the PC prior:

``` r
odds_ratio <- function(name) unlist(inla.zmarginal(inla.tmarginal(exp, fit_pc$marginals.fixed[[name]]),
                                                   silent = TRUE))
t(sapply(c(x1 = "x1", x2 = "x2", "x1:x2" = "x1:x2"), odds_ratio))
```

               mean        sd quant0.025 quant0.25  quant0.5 quant0.75 quant0.975
    x1    1.1376372 0.3521156  0.5818796 0.8912273 1.0911978 1.3297238   1.962891
    x2    4.0065979 1.1110159  2.2945314 3.2456273 3.8463316 4.5752518   6.668259
    x1:x2 0.4792138 0.2118721  0.1851533 0.3326502 0.4399371 0.5792016   1.003974

The cucumber extract multiplies the odds of germination of seed 75 by
about 4 (95% credible interval 2.3 to 6.7). On bean, the two seeds do
not clearly differ. For seed 73, the interaction, an odds ratio of about
0.48, halves the effect of the extract, though its interval reaches 1.

## The beta-binomial model

The beta-binomial model puts the overdispersion in the likelihood
instead: given the covariates, a plate’s probability of germination has
a beta distribution, with an overdispersion parameter $\rho$ between 0
and 1, the correlation between two seeds of the same plate. There is no
plate effect:

``` r
fit_bb <- inla(r ~ x1 * x2, family = "betabinomial", data = seeds, Ntrials = n,
               control.predictor = list(compute = TRUE),
               control.compute = list(dic = TRUE, waic = TRUE))
fit_bb$summary.fixed
```

                       mean        sd 0.025quant    0.5quant  0.975quant
    (Intercept) -0.53147403 0.2272673 -0.9771077 -0.53346497 -0.07423186
    x1           0.03945443 0.3594396 -0.6880321  0.04501045  0.73486803
    x2           1.33134596 0.3251598  0.6818127  1.33244394  1.97356648
    x1:x2       -0.82199221 0.4992148 -1.8119621 -0.82131505  0.16510233
                       mode          kld
    (Intercept) -0.53328567 1.856924e-08
    x1           0.04470765 4.711590e-08
    x2           1.33211730 2.948631e-08
    x1:x2       -0.82106858 4.674598e-08

``` r
fit_bb$summary.hyperpar
```

                                                           mean         sd
    overdispersion for the betabinomial observations 0.04174022 0.02464149
                                                     0.025quant   0.5quant
    overdispersion for the betabinomial observations 0.00985086 0.03654614
                                                     0.975quant       mode
    overdispersion for the betabinomial observations  0.1038105 0.02739048

The two models describe the overdispersion differently, but agree on the
effects of seed and extract, the beta-binomial model with posterior
standard deviations about 20% larger than the GLMM’s with the PC prior.
The correlation between two seeds of the same plate is about 0.04.

The deviance information criterion (DIC, Spiegelhalter et al. 2002) and
the widely applicable information criterion (WAIC, Watanabe 2010)
compare the three fits; smaller is better:

``` r
fits <- list(fit, fit_pc, fit_bb)
data.frame(model = c("GLMM, default prior", "GLMM, PC prior", "beta-binomial"),
           DIC = sapply(fits, function(f) f$dic$dic), WAIC = sapply(fits, function(f) f$waic$waic))
```

                    model      DIC     WAIC
    1 GLMM, default prior 117.6946 121.8482
    2      GLMM, PC prior 112.4842 112.4537
    3       beta-binomial 119.2970 118.2108

The GLMM with the PC prior has the smallest DIC and WAIC, and that with
the default prior, which has nearly no plate effects, larger ones. The
GLMMs’ criteria are conditional on the plate effects, while the
beta-binomial likelihood averages over the overdispersion, so they do
not compare the GLMMs with the beta-binomial model like with like
(Millar 2009); the [model criteria
vignette](../../09_model_criteria/R/09_model_criteria.qmd) shows this
for counts.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the three models with the
forked build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variables `INLA_FORK_LIB` and `INLA_FORK_CALL` (see the
vignettes’ README), and writes the summaries of both builds’ fits for
the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
write_rinla_results(list(default = fit, pc = fit_pc, betabinomial = fit_bb), "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(seeds) {
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    fit_model <- function(formula, family) {
        inla(formula, family = family, data = seeds, Ntrials = n,
             control.predictor = list(compute = TRUE),
             control.compute = list(dic = TRUE, waic = TRUE))
    }
    fits <- list(default = fit_model(r ~ x1 * x2 + f(plate, model = "iid"), "binomial"),
                 pc = fit_model(r ~ x1 * x2 + f(plate, model = "iid", hyper = pc), "binomial"),
                 betabinomial = fit_model(r ~ x1 * x2, "betabinomial"))
    list(fits = fits, build = rinla_build())
}, seeds = seeds)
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
official_fits <- list(default = fit, pc = fit_pc, betabinomial = fit_bb)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
colnames(differences) <- c("GLMM, default prior", "GLMM, PC prior", "beta-binomial")
knitr::kable(ifelse(abs(differences) >= 1, sprintf("%.0f", differences), sprintf("%.1e", differences)),
             align = "r")
```

|                         | GLMM, default prior | GLMM, PC prior | beta-binomial |
|:------------------------|--------------------:|---------------:|--------------:|
| log marginal likelihood |             4.5e-08 |       -4.9e-09 |      -4.7e-07 |
| fixed effects (sd)      |             1.1e-08 |        2.4e-08 |       3.2e-07 |
| hyperparameters (sd)    |             1.4e-08 |        3.4e-07 |       3.3e-07 |

The two builds agree to within $3.4 \times 10^{-7}$ posterior standard
deviations. Fits with the official program plus a single fix show that
one fix explains all but about $5 \times 10^{-9}$ of the differences:
that of the skewness correction of the hyperparameters’ standard
deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which moves the summaries of the hyperparameters and the log marginal
likelihoods, and through them those of the fixed effects.

## Summary

In this vignette we:

1.  Saw overdispersion in the proportions of seeds germinating on 21
    plates of a 2 × 2 factorial experiment.
2.  Fitted a binomial GLMM with an iid plate effect, and saw R-INLA’s
    default prior on its precision all but remove the plate effects.
3.  Refitted the GLMM with a PC prior on the standard deviation of the
    plate effects, and compared the posteriors under the two priors.
4.  Turned log odds ratios into odds ratios with `inla.tmarginal()`.
5.  Fitted a beta-binomial model, and compared the three fits with DIC
    and WAIC.
6.  Refitted the three models with the forked build of R-INLA, and named
    the fixes behind the differences.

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

<div id="ref-crowder1978beta" class="csl-entry">

Crowder, Martin J. 1978. “Beta-Binomial Anova for Proportions.” *Applied
Statistics* 27 (1): 34–37. <https://doi.org/10.2307/2346223>.

</div>

<div id="ref-fong2010bayesian" class="csl-entry">

Fong, Y., H. Rue, and J. Wakefield. 2010. “Bayesian Inference for
Generalized Linear Mixed Models.” *Biostatistics* 11 (3): 397–412.
<https://doi.org/10.1093/biostatistics/kxp053>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-lunn2000winbugs" class="csl-entry">

Lunn, David J., Andrew Thomas, Nicky Best, and David Spiegelhalter.
2000. “WinBUGS - a Bayesian Modelling Framework: Concepts, Structure,
and Extensibility.” *Statistics and Computing* 10 (4): 325–37.
<https://doi.org/10.1023/A:1008929526011>.

</div>

<div id="ref-millar2009comparison" class="csl-entry">

Millar, Russell B. 2009. “Comparison of Hierarchical Bayesian Models for
Overdispersed Count Data Using DIC and Bayes’ Factors.” *Biometrics* 65
(3): 962–69. <https://doi.org/10.1111/j.1541-0420.2008.01162.x>.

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

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

</div>

<div id="ref-watanabe2010asymptotic" class="csl-entry">

Watanabe, Sumio. 2010. “Asymptotic Equivalence of Bayes Cross Validation
and Widely Applicable Information Criterion in Singular Learning
Theory.” *Journal of Machine Learning Research* 11 (116): 3571–94.
<https://jmlr.org/papers/v11/watanabe10a.html>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
