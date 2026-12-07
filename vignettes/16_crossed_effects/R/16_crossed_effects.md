# Crossed random effects: salamander mating, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Mating probabilities](#mating-probabilities)
  - [Variance components and
    correlations](#variance-components-and-correlations)
  - [Animals across experiments](#animals-across-experiments)
- [Comparison with MCMC](#comparison-with-mcmc)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Random effects are **crossed** when each level of one factor meets
several levels of another, and the other way round, so that neither is
nested in the other. In three experiments on salamanders, each female
was paired with six males and each male with six females, and each
pairing either mated or did not (McCullagh and Nelder 1989, sec. 14.5).
Some animals mate more readily than others, so each female and each male
has a random effect, and the binary outcome of a pairing depends on
both. The model is a **binary generalised linear mixed model** with
crossed effects:

$$Y_{ijk} \sim \text{Bernoulli}(\pi_{ijk}), \qquad
\operatorname{logit}(\pi_{ijk}) = \beta_0 + \beta_1 \text{fW}_i + \beta_2 \text{mW}_j
  + \beta_3 \text{fW}_i \text{mW}_j + \beta_4 \text{fall}_k + b^F_{ik} + b^M_{jk},$$

for female $i$ and male $j$ in experiment $k$. The same animals took
part in the first two experiments, so an animal’s effects in those two
are correlated, while the third experiment had animals of its own:

$$\begin{pmatrix} b^F_{i1} \\ b^F_{i2} \end{pmatrix} \sim N_2(\mathbf{0}, \mathbf{W}_F^{-1}), \qquad
b^F_{i3} \sim N(0, \kappa_F^{-1}),$$

and the same for the males, with $\mathbf{W}_M$ and $\kappa_M$.

| Term | Meaning |
|:---|:---|
| $Y_{ijk}$ | 1 if female $i$ and male $j$ mated in experiment $k$ |
| $\text{fW}_i$, $\text{mW}_j$ | 1 for a whiteside female or male, 0 for a roughbutt |
| $\text{fall}_k$ | 1 for the two experiments in the fall |
| $b^F_{ik}$, $b^M_{jk}$ | the random effects of the female and the male |
| $\mathbf{W}_F$, $\mathbf{W}_M$ | the precision matrices of the effects in experiments 1 and 2 |
| $\kappa_F$, $\kappa_M$ | the precisions of the effects in experiment 3 |

The vignette follows the R-INLA example of Jamil (2025), after the
analyses of Karim and Zeger (1992), who fitted crossed random effects to
these data by Gibbs sampling, Breslow and Clayton (1993), who fitted
them by penalised quasi-likelihood, and Fong et al. (2010), who
revisited all of Breslow and Clayton’s examples with INLA. The data come
from the glmm package (Knudson 2024). The model is fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and R (R Core
Team 2026), and checked against Markov chain Monte Carlo (MCMC) with
JAGS (Plummer 2003) through rjags (Plummer 2025), with figures drawn by
ggplot2 (Wickham 2016). The [Julia vignette](../16_crossed_effects.qmd)
fits the same model with IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(rjags)
```

    Loading required package: coda
    Linked to JAGS 4.3.1
    Loaded modules: basemod,bugs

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

In each experiment, two groups of 20 salamanders, each of five female
and five male roughbutts and as many whitesides, two populations that
live apart, were paired within the group: each female with three males
of each population (McCullagh and Nelder 1989, sec. 14.5). That makes 60
pairings per group and 120 per experiment. The first experiment took
place in the summer and the other two in the fall; the first two used
the same animals, and the third new ones.

The glmm package (Knudson 2024) has the 360 pairings, with the outcome
(`Mate`), the populations of the female and the male (`Cross`, `R` for
roughbutt and `W` for whiteside) and labels of the animals, 10 to 69,
which number the animals of each experiment apart:

``` r
data(salamander, package = "glmm")
str(salamander)
```

    'data.frame':   360 obs. of  4 variables:
     $ Mate  : num  1 1 1 1 1 1 0 0 0 0 ...
     $ Cross : Factor w/ 4 levels "R/R","R/W","W/R",..: 1 1 1 1 1 2 2 2 2 2 ...
     $ Female: Factor w/ 60 levels "10","11","12",..: 1 2 3 4 5 6 7 8 9 10 ...
     $ Male  : Factor w/ 60 levels "10","11","12",..: 1 5 2 4 3 19 18 16 20 17 ...

The package is distributed under the GNU General Public License, so the
data are not part of this repository: this vignette writes them to the
CSV file that the Julia vignette reads (render it first). The file gives
each pairing’s experiment and numbers its female and male 1 to 20 within
the experiment, the roughbutts 1 to 10 and the whitesides 11 to 20. As
in Jamil (2025), the $i$th female of the first experiment is the $i$th
female of the second, and likewise for the males.

``` r
label <- function(animal) as.integer(as.character(animal)) - 10
write.csv(data.frame(mate = salamander$Mate, cross = salamander$Cross,
                     experiment = label(salamander$Female) %/% 20 + 1,
                     female = label(salamander$Female) %% 20 + 1, male = label(salamander$Male) %% 20 + 1),
          "../salamander.csv", row.names = FALSE)
salamander <- read.csv("../salamander.csv")
head(salamander)
```

      mate cross experiment female male
    1    1   R/R          1      1    1
    2    1   R/R          1      2    5
    3    1   R/R          1      3    2
    4    1   R/R          1      4    4
    5    1   R/R          1      5    3
    6    1   R/W          1      6   19

Every experiment paired the same females and males:
<a href="#fig-design" class="quarto-xref">Figure 1</a> shows the
pairings and their outcomes. Each female (row) meets six males and each
male (column) six females, in two groups that never meet: the effects
are crossed within each group.

``` r
ggplot(salamander, aes(male, female, fill = factor(mate, labels = c("no", "yes")))) +
    geom_tile(colour = "white") +
    facet_wrap(~ experiment, labeller = label_both) +
    scale_fill_manual(values = c("grey80", "black"), name = "mated") +
    coord_equal() +
    theme_minimal()
```

<div id="fig-design">

![](16_crossed_effects_files/figure-commonmark/fig-design-1.svg)

Figure 1: The pairings of each experiment, black where they mated and
grey where they did not. Females and males 1 to 10 are roughbutts and 11
to 20 whitesides.

</div>

The covariates are indicators of a whiteside female (`fW`) and male
(`mW`), their product (`WW`) and the fall (`fall`):

``` r
salamander$fW <- as.integer(substr(salamander$cross, 1, 1) == "W")
salamander$mW <- as.integer(substr(salamander$cross, 3, 3) == "W")
salamander$WW <- salamander$fW * salamander$mW
salamander$fall <- as.integer(salamander$experiment > 1)
round(with(salamander, tapply(mate, list(cross, experiment), mean)), 2)
```

           1    2    3
    R/R 0.73 0.60 0.67
    R/W 0.67 0.47 0.53
    W/R 0.23 0.23 0.17
    W/W 0.70 0.67 0.63

Pairs from the same population mated about two times in three, roughbutt
females with whiteside males about one time in two, and whiteside
females with roughbutt males only about one time in five. Fewer pairs
mated in the fall than in the summer.

## The model

The model of the Overview has five fixed effects, with R-INLA’s default
priors: a flat prior for the intercept and $N(0, 1000)$ for the others.
The random effects have the priors of Jamil (2025), which come from Fong
et al. (2010, sec. 4.2):

$$\kappa_F, \kappa_M \sim \text{Gamma}(1, 0.622), \qquad
\mathbf{W}_F, \mathbf{W}_M \sim \text{Wishart}_2(3, \mathbf{R}^{-1}), \qquad
\mathbf{R} = \begin{pmatrix} 1.244 & 0 \\ 0 & 1.244 \end{pmatrix},$$

where $\text{Wishart}_2(r, \mathbf{R}^{-1})$ has density proportional to
$|\mathbf{W}|^{(r - 3)/2} \exp\{-\operatorname{tr}(\mathbf{R}\mathbf{W})/2\}$
and mean $r\mathbf{R}^{-1}$. That makes eight hyperparameters: the
precisions of the two components of each bivariate effect and their
correlation, and the two precisions of the third experiment.

Fong et al. (2010, sec. 4.2) choose such priors by the range of the
effects they imply. If $b \mid \kappa \sim N(0, \kappa^{-1})$ and
$\kappa \sim \text{Gamma}(a_1, a_2)$, then $b$ has a Student $t$
distribution with $2a_1$ degrees of freedom and scale $\sqrt{a_2/a_1}$.
On the logit scale, $e^b$ is an animal’s **residual odds ratio**, and
with $a_1 = 1$ (two degrees of freedom) and $a_2 = 0.622$, it lies
between 0.1 and 10 with probability 0.9:

``` r
exp(qt(c(0.05, 0.95), df = 2) * sqrt(0.622))
```

    [1]  0.09996808 10.00319303

The Wishart prior gives each component of a bivariate effect the same
$t$ distribution, with $r - 1 = 2$ degrees of freedom and squared scale
$R_{kk}/2 = 0.622$, and no correlation a priori (Fong et al. 2010, sec.
4.2): the effects of all three experiments have the same prior.

## Fitting the model

R-INLA’s `iid2d` model holds the bivariate effects of the 20 females as
one vector of 40: the effects in the first experiment are its first 20
elements and those in the second its last 20. Its index is the female’s
number in the first experiment and the number plus 20 in the second, and
`NA` in the third, where the term is absent. The `iid` terms of the
third experiment are indexed the other way round:

``` r
first_two <- salamander$experiment < 3
salamander$f12 <- ifelse(first_two, salamander$female + 20 * (salamander$experiment - 1), NA)
salamander$m12 <- ifelse(first_two, salamander$male + 20 * (salamander$experiment - 1), NA)
salamander$f3 <- ifelse(first_two, NA, salamander$female)
salamander$m3 <- ifelse(first_two, NA, salamander$male)
salamander[c(1, 121, 241), c("experiment", "female", "male", "f12", "m12", "f3", "m3")]
```

        experiment female male f12 m12 f3 m3
    1            1      1    1   1   1 NA NA
    121          2      1    1  21  21 NA NA
    241          3      1    1  NA  NA  1  1

The first pairing of each experiment, female 1 with male 1, takes
elements 1 and 21 of the bivariate effects in the first two experiments,
and element 1 of the `iid` effects in the third.

The Wishart prior is the `wishart2d` prior of the first hyperparameter
of `iid2d`, with parameters $(r, R_{11}, R_{22}, R_{12})$. A crossed
design needs nothing more than one `f()` term per factor. Four linear
combinations give the linear predictor of each pairing of populations in
the summer, for animals with zero effects:

``` r
wishart <- list(theta1 = list(prior = "wishart2d", param = c(3, 1.244, 1.244, 0)))
gamma_prior <- list(prec = list(prior = "loggamma", param = c(1, 0.622)))
formula <- mate ~ fW + mW + WW + fall +
    f(f12, model = "iid2d", n = 40, hyper = wishart) + f(m12, model = "iid2d", n = 40, hyper = wishart) +
    f(f3, model = "iid", hyper = gamma_prior) + f(m3, model = "iid", hyper = gamma_prior)
crosses <- inla.make.lincombs("(Intercept)" = rep(1, 4), fW = c(0, 0, 1, 1), mW = c(0, 1, 0, 1),
                              WW = c(0, 0, 0, 1))
fit <- inla(formula, family = "binomial", data = salamander, lincomb = crosses)
summary(fit)
```

    Time used:
        Pre = 0.796, Running = 1.32, Post = 0.103, Total = 2.21 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept)  1.389 0.508      0.415    1.379      2.418  1.379   0
    fW          -2.916 0.508     -3.946   -2.905     -1.949 -2.905   0
    mW          -0.697 0.475     -1.647   -0.692      0.223 -0.692   0
    WW           3.561 0.576      2.453    3.554      4.713  3.554   0
    fall        -0.564 0.466     -1.498   -0.560      0.343 -0.560   0

    Linear combinations (derived):
        ID   mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    lc1  1  1.388 0.507      0.415    1.378      2.414  1.378   0
    lc2  2  0.692 0.487     -0.256    0.687      1.668  0.687   0
    lc3  3 -1.527 0.527     -2.583   -1.522     -0.504 -1.521   0
    lc4  4  1.337 0.501      0.378    1.327      2.354  1.327   0

    Random effects:
      Name    Model
        f12 IID2D model
       m12 IID2D model
       f3 IID model
       m3 IID model

    Model hyperparameters:
                                      mean    sd 0.025quant 0.5quant 0.975quant
    Precision for f12 (component 1)  1.277 1.105      0.238    0.964      4.216
    Precision for f12 (component 2)  1.084 0.847      0.234    0.852      3.334
    Rho1:2 for f12                  -0.102 0.419     -0.809   -0.124      0.708
    Precision for m12 (component 1)  1.550 1.177      0.324    1.234      4.658
    Precision for m12 (component 2)  1.121 0.797      0.261    0.913      3.220
    Rho1:2 for m12                   0.700 0.207      0.155    0.753      0.945
    Precision for f3                 2.540 1.959      0.511    2.013      7.714
    Precision for m3                 0.788 0.518      0.213    0.657      2.150
                                      mode
    Precision for f12 (component 1)  0.568
    Precision for f12 (component 2)  0.540
    Rho1:2 for f12                  -0.255
    Precision for m12 (component 1)  0.780
    Precision for m12 (component 2)  0.608
    Rho1:2 for m12                   0.855
    Precision for f3                 1.250
    Precision for m3                 0.463

    Marginal log-Likelihood:  -228.19 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects

``` r
fit$summary.fixed
```

                      mean        sd 0.025quant   0.5quant 0.975quant       mode
    (Intercept)  1.3889791 0.5079600  0.4146462  1.3792932  2.4183359  1.3794825
    fW          -2.9158483 0.5079081 -3.9455228 -2.9050640 -1.9493533 -2.9054553
    mW          -0.6968354 0.4747192 -1.6472486 -0.6916129  0.2234482 -0.6918186
    WW           3.5614650 0.5760547  2.4528942  3.5539673  4.7134533  3.5541164
    fall        -0.5644184 0.4655638 -1.4984420 -0.5597738  0.3429379 -0.5600164
                         kld
    (Intercept) 7.323082e-08
    fW          1.121233e-07
    mW          4.571241e-08
    WW          4.426908e-08
    fall        2.617633e-08

On the odds scale, with the posterior medians and 95% credible
intervals:

``` r
exp(fit$summary.fixed[, c("0.5quant", "0.025quant", "0.975quant")])
```

                   0.5quant 0.025quant  0.975quant
    (Intercept)  3.97209313  1.5138350  11.2271602
    fW           0.05474529  0.0193411   0.1423661
    mW           0.50076771  0.1925790   1.2503808
    WW          34.95170597 11.6219346 111.4363202
    fall         0.57133831  0.2234781   1.4090813

A whiteside female paired with a roughbutt male has about 0.05 times the
odds of mating of a roughbutt pair (`fW`), and a roughbutt female with a
whiteside male about half (`mW`), though that interval includes 1. The
interaction (`WW`) brings whiteside pairs back to the odds of roughbutt
pairs. The fall lowers the odds by about 40%, with an interval that
includes no change.

### Mating probabilities

The linear combinations, mapped through the inverse logit, are the
probabilities that the pairs of each kind mate in the summer, for
animals of average readiness:

``` r
probabilities <- t(sapply(fit$marginals.lincomb.derived, function(m) {
    unlist(inla.zmarginal(inla.tmarginal(plogis, m), silent = TRUE)[c("mean", "quant0.025", "quant0.975")])
}))
rownames(probabilities) <- c("R/R", "R/W", "W/R", "W/W")
round(probabilities, 3)
```

         mean quant0.025 quant0.975
    R/R 0.789      0.603      0.917
    R/W 0.658      0.437      0.840
    W/R 0.191      0.070      0.375
    W/W 0.781      0.594      0.913

Pairs from the same population mate with probability of about 0.79, a
roughbutt female and a whiteside male with about 0.66, and a whiteside
female and a roughbutt male with only about 0.19: the populations are
partly isolated, mostly through the whiteside females.

### Variance components and correlations

The posteriors of the standard deviations of the effects are those of
$\kappa^{-1/2}$ for each precision $\kappa$; the correlations are
hyperparameters themselves:

``` r
sd_summary <- function(fit) {
    precisions <- grep("^Log precision", names(fit$internal.marginals.hyperpar), value = TRUE)
    summaries <- t(sapply(precisions, function(k) {
        m <- inla.tmarginal(function(t) exp(-t / 2), fit$internal.marginals.hyperpar[[k]])
        unlist(inla.zmarginal(m, silent = TRUE)[c("mean", "sd", "quant0.025", "quant0.5", "quant0.975")])
    }))
    dimnames(summaries) <- list(sub("^Log precision", "SD", precisions),
                                c("mean", "sd", "0.025quant", "0.5quant", "0.975quant"))
    summaries
}
round(sd_summary(fit), 3)
```

                              mean    sd 0.025quant 0.5quant 0.975quant
    SD for f12 (component 1) 1.082 0.399      0.490    1.019      2.038
    SD for f12 (component 2) 1.141 0.387      0.551    1.084      2.057
    SD for m12 (component 1) 0.953 0.330      0.465    0.899      1.747
    SD for m12 (component 2) 1.100 0.356      0.560    1.046      1.945
    SD for f3                0.749 0.265      0.362    0.704      1.390
    SD for m3                1.283 0.378      0.685    1.235      2.158

``` r
round(fit$summary.hyperpar[grep("^Rho", rownames(fit$summary.hyperpar)), 1:5], 3)
```

                     mean    sd 0.025quant 0.5quant 0.975quant
    Rho1:2 for f12 -0.102 0.419     -0.809   -0.124      0.708
    Rho1:2 for m12  0.700 0.207      0.155    0.753      0.945

The standard deviations of the animals’ effects have posterior means of
about 0.75 to 1.3 on the logit scale, all with wide intervals. The
males’ effects in the summer and the fall are strongly correlated, with
a posterior mean of 0.70, while the females’ correlation is near zero
and very uncertain.

### Animals across experiments

<a href="#fig-animals" class="quarto-xref">Figure 2</a> sets each
animal’s effect in the fall experiment against its effect in the summer
one. A male that mated readily in the summer mostly did so in the fall
too; the females show no such pattern.

``` r
effects <- rbind(data.frame(sex = "females", summer = fit$summary.random$f12$mean[1:20],
                            fall = fit$summary.random$f12$mean[21:40]),
                 data.frame(sex = "males", summer = fit$summary.random$m12$mean[1:20],
                            fall = fit$summary.random$m12$mean[21:40]))
ggplot(effects, aes(summer, fall)) +
    geom_abline(linetype = "dashed", colour = "grey50") +
    geom_point() +
    facet_wrap(~ sex) +
    coord_equal() +
    labs(x = "effect in experiment 1 (summer)", y = "effect in experiment 2 (fall)") +
    theme_minimal()
```

<div id="fig-animals">

![](16_crossed_effects_files/figure-commonmark/fig-animals-1.svg)

Figure 2: Posterior means of the effects of the animals in the first two
experiments; the dashed line is equality.

</div>

## Comparison with MCMC

INLA approximates the posterior of the latent effects given the
hyperparameters by a Gaussian, and that of the hyperparameters by a
Laplace approximation, both least accurate for binary data with few
observations per effect (Fong et al. 2010), as here: six pairings per
animal and experiment. MCMC samples the same posterior without that
approximation. JAGS (Plummer 2003) samples the model with the same
priors, but for the intercept’s, a normal prior with variance $10^6$ in
place of the flat one. The bivariate effects of an animal are a row of a
matrix, whose third column holds its effect in the third experiment.
Four chains of 12,000 iterations, the first 2,000 discarded and every
second kept, give 20,000 draws, with seeds that make them reproducible:

``` r
salamander_jags <- "
model {
    for (n in 1:N) {
        mate[n] ~ dbern(p[n])
        logit(p[n]) <- beta0 + beta[1] * fW[n] + beta[2] * mW[n] + beta[3] * WW[n] + beta[4] * fall[n] +
            bF[female[n], experiment[n]] + bM[male[n], experiment[n]]
    }
    for (i in 1:20) {
        bF[i, 1:2] ~ dmnorm(zero, WF)
        bM[i, 1:2] ~ dmnorm(zero, WM)
        bF[i, 3] ~ dnorm(0, kappaF)
        bM[i, 3] ~ dnorm(0, kappaM)
    }
    beta0 ~ dnorm(0, 1.0E-6)
    for (k in 1:4) {
        beta[k] ~ dnorm(0, 0.001)
    }
    WF ~ dwish(R, 3)
    WM ~ dwish(R, 3)
    kappaF ~ dgamma(1, 0.622)
    kappaM ~ dgamma(1, 0.622)
}"
load.module("glm")
```

    module glm loaded

``` r
jags_data <- c(as.list(salamander[c("mate", "fW", "mW", "WW", "fall", "female", "male", "experiment")]),
               list(N = nrow(salamander), zero = c(0, 0), R = diag(1.244, 2)))
inits <- lapply(1:4, function(k) list(.RNG.name = "base::Mersenne-Twister", .RNG.seed = k))
sampler <- jags.model(textConnection(salamander_jags), jags_data, inits = inits, n.chains = 4, quiet = TRUE)
update(sampler, 2000, progress.bar = "none")
samples <- coda.samples(sampler, c("beta0", "beta", "WF", "WM", "kappaF", "kappaM"), n.iter = 10000, thin = 2,
                        progress.bar = "none")
```

The chains agree (potential scale reduction factors of at most 1.003
(Gelman and Rubin 1992)) and the effective sample sizes are in the
thousands:

``` r
max(gelman.diag(samples, multivariate = FALSE)$psrf[, 1])
```

    [1] 1.003165

``` r
range(effectiveSize(samples))
```

    [1]  3474.693 17818.874

The standard deviations and correlations follow from the precision
matrices: for a $2 \times 2$ precision matrix $\mathbf{W}$, the standard
deviations are $\sqrt{W_{22}/|\mathbf{W}|}$ and
$\sqrt{W_{11}/|\mathbf{W}|}$, and the correlation is
$-W_{12}/\sqrt{W_{11}W_{22}}$.

``` r
draws <- as.matrix(samples)
bivariate <- function(W) {
    det <- W[, 1] * W[, 4] - W[, 2]^2
    cbind(sqrt(W[, 4] / det), sqrt(W[, 1] / det), -W[, 2] / sqrt(W[, 1] * W[, 4]))
}
mcmc <- cbind(draws[, c("beta0", "beta[1]", "beta[2]", "beta[3]", "beta[4]")],
              bivariate(draws[, c("WF[1,1]", "WF[2,1]", "WF[1,2]", "WF[2,2]")]),
              bivariate(draws[, c("WM[1,1]", "WM[2,1]", "WM[1,2]", "WM[2,2]")]),
              1 / sqrt(draws[, c("kappaF", "kappaM")]))
hyper_names <- c("SD for f12 (component 1)", "SD for f12 (component 2)", "Rho1:2 for f12",
                 "SD for m12 (component 1)", "SD for m12 (component 2)", "Rho1:2 for m12", "SD for f3", "SD for m3")
colnames(mcmc) <- c(rownames(fit$summary.fixed), hyper_names)
```

The same quantities from INLA, beside MCMC’s, with their posterior
means, standard deviations and 95% intervals:

``` r
columns <- c("mean", "sd", "0.025quant", "0.975quant")
inla_summary <- rbind(as.matrix(fit$summary.fixed[, columns]), sd_summary(fit)[, columns],
                      as.matrix(fit$summary.hyperpar[grep("^Rho", rownames(fit$summary.hyperpar)), columns]))
mcmc_summary <- t(apply(mcmc, 2, function(x) c(mean(x), sd(x), quantile(x, c(0.025, 0.5, 0.975)))))
colnames(mcmc_summary) <- c("mean", "sd", "q025", "q50", "q975")
comparison <- data.frame(inla_summary[colnames(mcmc), ], mcmc_summary[, c("mean", "sd", "q025", "q975")])
dimnames(comparison) <- list(colnames(mcmc), c("INLA mean", "INLA sd", "INLA 2.5%", "INLA 97.5%",
                                                "MCMC mean", "MCMC sd", "MCMC 2.5%", "MCMC 97.5%"))
knitr::kable(comparison, digits = 3)
```

|  | INLA mean | INLA sd | INLA 2.5% | INLA 97.5% | MCMC mean | MCMC sd | MCMC 2.5% | MCMC 97.5% |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| (Intercept) | 1.389 | 0.508 | 0.415 | 2.418 | 1.409 | 0.538 | 0.373 | 2.501 |
| fW | -2.916 | 0.508 | -3.946 | -1.949 | -2.928 | 0.538 | -4.032 | -1.918 |
| mW | -0.697 | 0.475 | -1.647 | 0.223 | -0.704 | 0.489 | -1.679 | 0.242 |
| WW | 3.561 | 0.576 | 2.453 | 4.713 | 3.580 | 0.616 | 2.433 | 4.831 |
| fall | -0.564 | 0.466 | -1.498 | 0.343 | -0.576 | 0.487 | -1.553 | 0.383 |
| SD for f12 (component 1) | 1.082 | 0.399 | 0.490 | 2.038 | 1.151 | 0.400 | 0.524 | 2.078 |
| SD for f12 (component 2) | 1.141 | 0.387 | 0.551 | 2.057 | 1.219 | 0.411 | 0.572 | 2.174 |
| Rho1:2 for f12 | -0.102 | 0.419 | -0.809 | 0.708 | -0.070 | 0.404 | -0.777 | 0.701 |
| SD for m12 (component 1) | 0.953 | 0.330 | 0.465 | 1.747 | 0.948 | 0.319 | 0.454 | 1.674 |
| SD for m12 (component 2) | 1.100 | 0.356 | 0.560 | 1.945 | 1.109 | 0.365 | 0.538 | 1.952 |
| Rho1:2 for m12 | 0.700 | 0.207 | 0.155 | 0.945 | 0.620 | 0.264 | -0.069 | 0.927 |
| SD for f3 | 0.749 | 0.265 | 0.362 | 1.390 | 0.798 | 0.288 | 0.391 | 1.479 |
| SD for m3 | 1.283 | 0.378 | 0.685 | 2.158 | 1.098 | 0.467 | 0.418 | 2.155 |

The fixed effects agree: INLA’s posterior means are within 0.04
posterior standard deviations of MCMC’s, though its standard deviations
are 3 to 7% smaller. So do most of the hyperparameters
(<a href="#fig-mcmc" class="quarto-xref">Figure 3</a>), with two
exceptions. MCMC puts much more weight on small values of the standard
deviation of the males’ effects in the third experiment (`SD for m3`),
with a 2.5% quantile of 0.418 against INLA’s 0.685, and gives the
correlation of the males’ effects (`Rho1:2 for m12`) a longer lower
tail, with a 2.5% quantile of -0.069 against INLA’s 0.155.

``` r
inla_density <- function(k) {
    if (startsWith(k, "Rho")) {
        x <- seq(-0.999, 0.999, length.out = 300)
        return(data.frame(x = x, y = inla.dmarginal(x, fit$marginals.hyperpar[[k]])))
    }
    x <- seq(0.01, 3, length.out = 300)
    internal <- fit$internal.marginals.hyperpar[[sub("^SD", "Log precision", k)]]
    data.frame(x = x, y = inla.dmarginal(-2 * log(x), internal) * 2 / x)
}
mcmc_density <- function(k) {
    limits <- if (startsWith(k, "Rho")) c(-1, 1) else c(0, 3)
    d <- density(mcmc[, k], from = limits[1], to = limits[2], n = 300)
    data.frame(x = d$x, y = d$y)
}
densities <- do.call(rbind, lapply(hyper_names, function(k) {
    rbind(data.frame(parameter = k, method = "INLA", inla_density(k)),
          data.frame(parameter = k, method = "MCMC", mcmc_density(k)))
}))
densities$parameter <- factor(densities$parameter, levels = hyper_names)
ggplot(densities, aes(x, y, linetype = method)) +
    geom_line() +
    facet_wrap(~ parameter, scales = "free", nrow = 2) +
    scale_linetype_manual(values = c(INLA = "solid", MCMC = "dashed")) +
    labs(x = NULL, y = "posterior density", linetype = NULL) +
    theme_minimal() +
    theme(legend.position = "bottom")
```

<div id="fig-mcmc">

![](16_crossed_effects_files/figure-commonmark/fig-mcmc-1.svg)

Figure 3: Posterior densities of the standard deviations and
correlations of the random effects, from INLA (solid) and MCMC (dashed).

</div>

With six binary outcomes per animal and experiment, the data say little
about each animal’s effect, and the Laplace approximation behind INLA’s
posterior of the hyperparameters is at its weakest. The conclusions
about the populations, from the fixed effects, are the same.

The MCMC summaries and densities are written for the Julia vignette’s
comparison:

``` r
jsonlite::write_json(list(summary = c(list(name = I(colnames(mcmc))), lapply(as.data.frame(mcmc_summary), I)),
                          density = lapply(setNames(hyper_names, hyper_names), function(k) as.list(mcmc_density(k))),
                          draws = nrow(mcmc)),
                     "results_mcmc.json", auto_unbox = TRUE, digits = I(10), pretty = TRUE)
```

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the model with the forked
build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variable `INLA_FORK_LIB` (see the vignettes’ README),
and writes the summaries of both builds’ fits for the Julia vignette’s
comparison.

``` r
source("../../rinla_builds.R")
write_rinla_results(list(salamander = fit), "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(formula, salamander, crosses, wishart, gamma_prior) {
    environment(formula) <- environment()
    list(fit = inla(formula, family = "binomial", data = salamander, lincomb = crosses), build = rinla_build())
}, formula = formula, salamander = salamander, crosses = crosses, wishart = wishart, gamma_prior = gamma_prior)
write_rinla_results(list(salamander = forked$fit), "fixes", info = forked$build)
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
differences <- c("log marginal likelihood" = unname(fit$mlik[1, 1] - forked$fit$mlik[1, 1]),
                 "fixed effects (sd)" = largest(fit$summary.fixed, forked$fit$summary.fixed),
                 "hyperparameters (sd)" = largest(fit$summary.hyperpar, forked$fit$summary.hyperpar))
knitr::kable(data.frame(difference = ifelse(differences == 0, "0", sprintf("%.1e", differences)),
                        row.names = names(differences)), align = "r")
```

|                         | difference |
|:------------------------|-----------:|
| log marginal likelihood |   -2.2e-07 |
| fixed effects (sd)      |    9.9e-08 |
| hyperparameters (sd)    |    2.1e-06 |

The differences are tiny, at most 2e-6 posterior standard deviations. As
a refit with the official program plus one fix shows, they come from the
fix of the skewness correction of the hyperparameters’ standard
deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which alone leaves differences of about 1e-8.

## Summary

In this vignette we:

1.  Wrote the salamander matings from the glmm package to a CSV file,
    and drew their crossed design.
2.  Fitted a binary model with crossed random effects of the females and
    the males: correlated effects (`iid2d`) for the animals of the first
    two experiments and independent ones (`iid`) for the third, with the
    Wishart and gamma priors of Fong, Rue and Wakefield.
3.  Summarised the fixed effects as odds ratios and, through linear
    combinations, as mating probabilities, and the random effects by
    their standard deviations and correlations.
4.  Checked the fit against MCMC with JAGS: the fixed effects agree, and
    one standard deviation and one correlation do not.
5.  Refitted the model with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-breslow1993approximate" class="csl-entry">

Breslow, N. E., and D. G. Clayton. 1993. “Approximate Inference in
Generalized Linear Mixed Models.” *Journal of the American Statistical
Association* 88 (421): 9–25.
<https://doi.org/10.1080/01621459.1993.10594284>.

</div>

<div id="ref-fong2010bayesian" class="csl-entry">

Fong, Y., H. Rue, and J. Wakefield. 2010. “Bayesian Inference for
Generalized Linear Mixed Models.” *Biostatistics* 11 (3): 397–412.
<https://doi.org/10.1093/biostatistics/kxp053>.

</div>

<div id="ref-gelman1992inference" class="csl-entry">

Gelman, Andrew, and Donald B. Rubin. 1992. “Inference from Iterative
Simulation Using Multiple Sequences.” *Statistical Science* 7 (4):
457–72. <https://doi.org/10.1214/ss/1177011136>.

</div>

<div id="ref-jamil2025salamander" class="csl-entry">

Jamil, Haziq. 2025. *Salamander Mating Data*. R-INLA examples.
<https://www.r-inla.org/examples/salamander/salamander/salamander.html>.

</div>

<div id="ref-karim1992generalized" class="csl-entry">

Karim, M. Rezaul, and Scott L. Zeger. 1992. “Generalized Linear Models
with Random Effects; Salamander Mating Revisited.” *Biometrics* 48 (2):
631–44. <https://doi.org/10.2307/2532317>.

</div>

<div id="ref-knudson2024glmm" class="csl-entry">

Knudson, Christina. 2024. *Glmm: Generalized Linear Mixed Models via
Monte Carlo Likelihood Approximation*.
<https://CRAN.R-project.org/package=glmm>.

</div>

<div id="ref-mccullagh1989generalized" class="csl-entry">

McCullagh, P., and J. A. Nelder. 1989. *Generalized Linear Models*.
Springer US. <https://doi.org/10.1007/978-1-4899-3242-6>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-plummer2003jags" class="csl-entry">

Plummer, Martyn. 2003. “JAGS: A Program for Analysis of Bayesian
Graphical Models Using Gibbs Sampling.” In *Proceedings of the 3rd
International Workshop on Distributed Statistical Computing (DSC 2003)*,
edited by Kurt Hornik, Friedrich Leisch, and Achim Zeileis. Vienna,
Austria.
<https://www.r-project.org/conferences/DSC-2003/Proceedings/Plummer.pdf>.

</div>

<div id="ref-plummer2025rjags" class="csl-entry">

Plummer, Martyn. 2025. *Rjags: Bayesian Graphical Models Using MCMC*.
<https://doi.org/10.32614/CRAN.package.rjags>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
