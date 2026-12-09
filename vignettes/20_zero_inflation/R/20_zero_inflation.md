# Zero-inflated and hurdle models, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The zero-inflated negative binomial
    model](#the-zero-inflated-negative-binomial-model)
  - [Zero probabilities](#zero-probabilities)
- [Comparing the models](#comparing-the-models)
- [A hurdle with its own predictor for the
  zeros](#a-hurdle-with-its-own-predictor-for-the-zeros)
- [Zero inflation that depends on
  covariates](#zero-inflation-that-depends-on-covariates)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Counts often have more zeros than a Poisson or negative binomial model
predicts. Two kinds of model add them. A **zero-inflated** model
(Lambert 1992) mixes a point mass at zero with a count distribution $f$:
a zero is either structural, with probability $p$, or a zero of $f$. A
**hurdle** model (Mullahy 1986) separates the zeros from the positive
counts: a zero has probability $p$, and a positive count follows $f$
truncated at zero. R-INLA has three types of each, for $f$ Poisson or
negative binomial with mean $\lambda_i$:

| Type | R-INLA | $P(Y_i = 0)$ | $P(Y_i = y)$, $y > 0$ |
|:---|:---|:---|:---|
| 0, hurdle | `zeroinflatedpoisson0` | $p$ | $(1 - p)\, f(y) / (1 - f(0))$ |
| 1, zero-inflated | `zeroinflatedpoisson1` | $p + (1 - p) f(0)$ | $(1 - p)\, f(y)$ |
| 2, zero-inflated, $p$ from the mean | `zeroinflatedpoisson2` | $p_i + (1 - p_i) f(0)$, $p_i = 1 - \left(\frac{\lambda_i}{1 + \lambda_i}\right)^{\alpha}$ | $(1 - p_i)\, f(y)$ |

and likewise `zeroinflatednbinomial0`, `1` and `2`. In these, $p$ (or
$\alpha$) is a hyperparameter, the same for every observation. A zero
probability that depends on covariates needs a second linear predictor:
R-INLA’s `0poisson` family takes one made of fixed effects through
`inla.mdata()`, and a hurdle whose two parts have their own predictors
is two models, a binary one for the zeros and a zero-truncated one for
the positive counts.

The vignette follows Wang et al. (2018, ch. 4), whose data are the
numbers of articles of biochemistry PhD students (Long 1990), the
inlabru article on ZIP and ZAP models of Perepolkin and Lindgren (2026)
and Rustand et al. (2026, sec. 3.5); Zeileis et al. (2008) analyse the
same data by maximum likelihood. The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et
al. 2017, 2026; van Niekerk et al. 2023) and R (R Core Team 2026), with
figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../20_zero_inflation.qmd) fits the same models with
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

Long (1990) recorded the number of articles (`art`) that 915
biochemistry PhD students published in the last three years of their
PhD, with their sex (`fem`, 1 for women), marital status (`mar`, 1 for
married), number of children under six (`kid5`), the prestige of their
PhD department (`phd`) and the number of articles of their mentor in the
same years (`ment`). The data are distributed with brinla (Faraway et
al. 2023), the R package of Wang et al. (2018), under the GNU General
Public License, so they are not part of this repository: this vignette
reads them from brinla’s repository, at a fixed commit, and writes the
CSV file that the Julia vignette reads (render this vignette first).
brinla stores the mentors’ counts with rounding errors (7.999999 for 8),
which the CSV file rounds.

``` r
brinla <- "https://raw.githubusercontent.com/julianfaraway/brinla/80c4ea33c4319f194d9212e8b9dfde34396be662"
connection <- url(paste0(brinla, "/data/articles.rda"), "rb")
compressed <- readBin(connection, "raw", 1e7)
close(connection)
load(rawConnection(memDecompress(compressed, "unknown")))
write.csv(data.frame(art = articles$art, fem = as.integer(as.character(articles$fem)),
                     mar = as.integer(as.character(articles$mar)), kid5 = articles$kid5, phd = articles$phd,
                     ment = round(articles$ment)),
          "../articles.csv", row.names = FALSE)
articles <- read.csv("../articles.csv")
head(articles)
```

      art fem mar kid5  phd ment
    1   3   0   1    2 1.38    8
    2   0   0   0    0 4.29    7
    3   4   0   0    0 3.85   47
    4   1   0   1    1 3.59   19
    5   1   0   1    0 1.81    0
    6   1   0   1    1 3.59    6

``` r
table(articles$art)
```


      0   1   2   3   4   5   6   7   8   9  10  11  12  16  19 
    275 246 178  84  67  27  17  12   1   2   1   1   2   1   1 

``` r
c(mean = mean(articles$art), variance = var(articles$art))
```

        mean variance 
    1.692896 3.709742 

Almost a third of the students, 275, published nothing, and the variance
is more than twice the mean.

## The model

All the models share the linear predictor of the count’s mean (Wang et
al. 2018, ch. 4),

$$\log \lambda_i = \beta_0 + \beta_1 \text{fem}_i + \beta_2 \text{mar}_i + \beta_3 \text{kid5}_i
  + \beta_4 \text{phd}_i + \beta_5 \text{ment}_i,$$

with R-INLA’s default priors: $N(0, 1000)$ for the coefficients, a flat
prior for the intercept, and its defaults for the zero probability $p$
(a normal prior on its logit), for $\alpha$, and a penalised complexity
prior for the negative binomial’s size.

## Fitting the models

`control.compute` asks for WAIC and the conditional predictive ordinates
(CPOs) used to compare the models below.

``` r
formula <- art ~ fem + mar + kid5 + phd + ment
criteria <- list(waic = TRUE, cpo = TRUE)
families <- c(Poisson = "poisson", `negative binomial` = "nbinomial", ZIP0 = "zeroinflatedpoisson0",
              ZIP1 = "zeroinflatedpoisson1", ZIP2 = "zeroinflatedpoisson2", ZINB0 = "zeroinflatednbinomial0",
              ZINB1 = "zeroinflatednbinomial1", ZINB2 = "zeroinflatednbinomial2")
fits <- lapply(families, function(family) inla(formula, family = family, data = articles,
                                                control.compute = criteria))
summary(fits$ZINB1)
```

    Time used:
        Pre = 0.706, Running = 1.78, Post = 0.0513, Total = 2.54 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept)  0.277 0.139      0.004    0.277      0.550  0.277   0
    fem         -0.218 0.072     -0.360   -0.218     -0.076 -0.218   0
    mar          0.149 0.082     -0.011    0.149      0.310  0.149   0
    kid5        -0.176 0.053     -0.280   -0.176     -0.073 -0.176   0
    phd          0.015 0.036     -0.056    0.015      0.085  0.015   0
    ment         0.029 0.003      0.022    0.029      0.036  0.029   0

    Model hyperparameters:
                                                              mean    sd 0.025quant
    size for nbinomial_1 zero-inflated observations          2.407 0.313      1.848
    zero-probability parameter for zero-inflated nbinomial_1 0.014 0.015      0.001
                                                             0.5quant 0.975quant
    size for nbinomial_1 zero-inflated observations             2.387      3.080
    zero-probability parameter for zero-inflated nbinomial_1    0.009      0.054
                                                              mode
    size for nbinomial_1 zero-inflated observations          2.348
    zero-probability parameter for zero-inflated nbinomial_1 0.002

    Watanabe-Akaike information criterion (WAIC) ...: 3138.19
    Effective number of parameters .................: 7.46

    Marginal log-Likelihood:  -1605.47 
    CPO, PIT is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### The zero-inflated negative binomial model

The type 1 zero-inflated negative binomial model:

``` r
fits$ZINB1$summary.fixed
```

                       mean         sd   0.025quant    0.5quant  0.975quant
    (Intercept)  0.27700809 0.13925020  0.003834743  0.27702501  0.55008320
    fem         -0.21790408 0.07241556 -0.359887407 -0.21792179 -0.07582031
    mar          0.14917605 0.08183990 -0.011341502  0.14917568  0.30969574
    kid5        -0.17629414 0.05289480 -0.280014670 -0.17630280 -0.07252452
    phd          0.01457123 0.03591539 -0.055848913  0.01456269  0.08503981
    ment         0.02875212 0.00344877  0.022008456  0.02874434  0.03553988
                       mode          kld
    (Intercept)  0.27702447 2.962716e-11
    fem         -0.21792196 3.573648e-11
    mar          0.14917570 2.205283e-11
    kid5        -0.17630289 2.295895e-11
    phd          0.01456262 4.229434e-11
    ment         0.02874426 1.481574e-09

Women publish about $e^{-0.22} \approx 0.80$ times as many articles as
men, and each child under six lowers the rate by about 16%; each of the
mentor’s articles raises it by about 3%. The prestige of the department
makes no difference once the mentor’s output is known.

### Zero probabilities

The zero probabilities of the types 0 and 1, and the $\alpha$ of the
types 2, with their posterior means and 95% credible intervals:

``` r
zero_parameters <- do.call(rbind, lapply(names(fits)[3:8], function(k) {
    h <- fits[[k]]$summary.hyperpar
    keep <- grepl("zero-probability|alpha", rownames(h))
    data.frame(model = k, parameter = rownames(h)[keep], mean = h$mean[keep], lower = h$`0.025quant`[keep],
               upper = h$`0.975quant`[keep], row.names = NULL)
}))
knitr::kable(zero_parameters, digits = 3)
```

| model | parameter | mean | lower | upper |
|:---|:---|---:|---:|---:|
| ZIP0 | zero-probability parameter for zero-inflated poisson_0 | 0.301 | 0.271 | 0.331 |
| ZIP1 | zero-probability parameter for zero-inflated poisson_1 | 0.155 | 0.115 | 0.196 |
| ZIP2 | zero-probability parameter for zero-inflated poisson_2 | 0.462 | 0.341 | 0.592 |
| ZINB0 | zero-probability parameter for zero-inflated nbinomial_0 | 0.301 | 0.271 | 0.331 |
| ZINB1 | zero-probability parameter for zero-inflated nbinomial_1 | 0.014 | 0.001 | 0.054 |
| ZINB2 | parameter alpha for zero-inflated nbinomial2 | 0.158 | 0.069 | 0.293 |

The hurdles put the probability of a zero at the observed proportion,
about 0.30, as they must. The zero-inflated Poisson needs about 16%
structural zeros, but the zero-inflated negative binomial almost none,
about 1%: its overdispersion already accounts for the zeros.

## Comparing the models

The log marginal likelihood, WAIC (Watanabe 2010) and the logarithmic
score of the CPOs (Held et al. 2010), smaller being better for the last
two:

``` r
compare <- function(fits) {
    t(sapply(fits, function(fit) c(mlik = unname(fit$mlik[1, 1]), WAIC = fit$waic$waic,
                                   `log score` = -sum(log(fit$cpo$cpo)), failures = sum(fit$cpo$failure > 0))))
}
knitr::kable(compare(fits), digits = 1)
```

|                   |    mlik |   WAIC | log score | failures |
|:------------------|--------:|-------:|----------:|---------:|
| Poisson           | -1690.0 | 3321.8 |    1661.0 |        0 |
| negative binomial | -1602.6 | 3136.5 |    1568.2 |        0 |
| ZIP0              | -1680.4 | 3299.9 |    1650.0 |        0 |
| ZIP1              | -1661.7 | 3262.0 |    1631.1 |        0 |
| ZIP2              | -1656.3 | 3248.9 |    1624.5 |        0 |
| ZINB0             | -1630.8 | 3189.5 |    1594.8 |        0 |
| ZINB1             | -1605.9 | 3138.2 |    1569.1 |        0 |
| ZINB2             | -1614.2 | 3142.2 |    1571.1 |        0 |

The negative binomial models beat the Poisson ones by far: the counts
are overdispersed beyond their zeros. The plain negative binomial and
its zero-inflated versions of types 1 and 2 have WAICs about 105 to 115
below that of the best Poisson model, the type 2 zero-inflated one; the
plain negative binomial and the type 1 zero-inflated one are best and
nearly equal, and the hurdle (type 0) is the worst of the negative
binomial models. The expected numbers of zeros, at the posterior means
of the linear predictors and hyperparameters, show why:

``` r
lambda <- function(fit) exp(fit$summary.linear.predictor$mean)
hyper <- function(fit, pattern) fit$summary.hyperpar$mean[grep(pattern, rownames(fit$summary.hyperpar))]
p_zip <- hyper(fits$ZIP1, "zero-probability")
p_zinb <- hyper(fits$ZINB1, "zero-probability")
c(observed = sum(articles$art == 0),
  Poisson = sum(dpois(0, lambda(fits$Poisson))),
  `negative binomial` = sum(dnbinom(0, size = hyper(fits$`negative binomial`, "size"),
                                    mu = lambda(fits$`negative binomial`))),
  ZIP1 = sum(p_zip + (1 - p_zip) * dpois(0, lambda(fits$ZIP1))),
  ZINB1 = sum(p_zinb + (1 - p_zinb) * dnbinom(0, size = hyper(fits$ZINB1, "size"), mu = lambda(fits$ZINB1))))
```

             observed           Poisson negative binomial              ZIP1 
             275.0000          191.9250          276.2008          263.4795 
                ZINB1 
             278.8525 

The Poisson model predicts about 192 zeros of the 275 observed. The
negative binomial predicts about 276 without any inflation, while the
zero-inflated Poisson reaches about 263 only by adding structural zeros.

## A hurdle with its own predictor for the zeros

In the hurdles above, every student has the same probability of
publishing nothing. With their own linear predictor, the zeros and the
positive counts are two separate models, as their likelihoods factorise
(Mullahy 1986; Perepolkin and Lindgren 2026): a logistic regression of
whether a student published anything, and a zero-truncated Poisson model
(`nzpoisson`) of how many articles those who published wrote. Linear
combinations give the probability of publishing nothing for a married
man without young children, from a department of median prestige,
against his mentor’s output:

``` r
articles$published <- as.integer(articles$art > 0)
mentors <- 0:60
profile <- inla.make.lincombs(`(Intercept)` = rep(1, length(mentors)), mar = rep(1, length(mentors)),
                              phd = rep(median(articles$phd), length(mentors)), ment = mentors)
hurdle_zero <- inla(published ~ fem + mar + kid5 + phd + ment, family = "binomial", data = articles,
                    control.compute = criteria, lincomb = profile)
hurdle_count <- inla(formula, family = "nzpoisson", data = articles[articles$art > 0, ], control.compute = criteria)
parts <- function(fit) fit$summary.fixed[, c("mean", "0.025quant", "0.975quant")]
round(cbind(zero = parts(hurdle_zero), count = parts(hurdle_count)), 3)
```

                zero.mean zero.0.025quant zero.0.975quant count.mean
    (Intercept)     0.236          -0.343           0.816      0.668
    fem            -0.253          -0.565           0.059     -0.229
    mar             0.329          -0.026           0.683      0.097
    kid5           -0.287          -0.505          -0.069     -0.143
    phd             0.022          -0.134           0.178     -0.012
    ment            0.081           0.056           0.107      0.019
                count.0.025quant count.0.975quant
    (Intercept)            0.428            0.908
    fem                   -0.357           -0.101
    mar                   -0.046            0.240
    kid5                  -0.238           -0.048
    phd                   -0.074            0.049
    ment                   0.014            0.023

The two parts tell different stories. Children and the mentor change
both whether and how much a student publishes. Marriage mainly changes
whether, with a coefficient of about 0.33 in the zero part and 0.10 in
the count part, whose interval includes zero; sex mainly changes how
much, with a coefficient of about -0.23 in the count part, and an
interval that includes zero in the zero part. The criteria of the two
parts add up:

``` r
hurdle <- c(mlik = unname(hurdle_zero$mlik[1, 1] + hurdle_count$mlik[1, 1]),
            WAIC = hurdle_zero$waic$waic + hurdle_count$waic$waic,
            `log score` = -sum(log(hurdle_zero$cpo$cpo)) - sum(log(hurdle_count$cpo$cpo)))
round(hurdle, 1)
```

         mlik      WAIC log score 
      -1675.0    3241.9    1621.0 

The hurdle beats every Poisson model, the zero-inflated ones included,
but not the negative binomial models: the positive counts are still
overdispersed. <a href="#fig-zero" class="quarto-xref">Figure 1</a>
shows the probability of publishing nothing: about 0.35 for a student
whose mentor published nothing, falling to about 0.1 when the mentor
published 20 articles and 0.02 at 40.

``` r
zero_probability <- t(sapply(hurdle_zero$marginals.lincomb.derived, function(m) {
    unlist(inla.zmarginal(inla.tmarginal(function(x) 1 - plogis(x), m), silent = TRUE)[c("mean", "quant0.025",
                                                                                         "quant0.975")])
}))
zero_probability <- data.frame(ment = mentors, zero_probability)
round(zero_probability[mentors %in% c(0, 10, 20, 40), ], 3)
```

         ment  mean quant0.025 quant0.975
    lc01    0 0.348      0.275      0.426
    lc11   10 0.192      0.147      0.243
    lc21   20 0.096      0.062      0.141
    lc41   40 0.022      0.008      0.048

``` r
ggplot(zero_probability, aes(ment, mean)) +
    geom_ribbon(aes(ymin = quant0.025, ymax = quant0.975), alpha = 0.2) +
    geom_line() +
    labs(x = "mentor's articles", y = "probability of no article") +
    theme_minimal()
```

<div id="fig-zero">

![](20_zero_inflation_files/figure-commonmark/fig-zero-1.svg)

Figure 1: Posterior mean and 95% credible interval of the probability
that a married man without young children, from a department of median
prestige, publishes no article, against his mentor’s articles.

</div>

## Zero inflation that depends on covariates

R-INLA’s `0poisson` family is a zero-inflated Poisson whose zero
probability has a second linear predictor of fixed effects. Its response
is built by `inla.mdata()`: the counts and their offsets $E$, then the
covariates of the zero probability, here an intercept and the mentor’s
articles in tens (`ment10`). The coefficients of that predictor are
hyperparameters, which R-INLA finds by numerical optimisation and
differentiation, best done with covariates of order 1: with the mentor’s
articles in units, R-INLA finds negative eigenvalues in the Hessian at
the mode and has to rerun, and the posterior standard deviations are
unreliable. Their default priors, normal with precision 10 and the
intercept’s mean at -4, favour a small zero probability; vaguer normal
priors with precision 0.1 let the data speak:

``` r
articles$E <- 1
articles$ment10 <- articles$ment / 10
zero_prior <- list(beta1 = list(param = c(0, 0.1)), beta2 = list(param = c(0, 0.1)))
fit_0poisson <- inla(inla.mdata(cbind(art, E), cbind(1, ment10)) ~ fem + mar + kid5 + phd + ment,
                     family = "0poisson", data = articles, control.compute = criteria,
                     control.family = list(hyper = zero_prior))
fit_0poisson$summary.hyperpar
```

                                           mean        sd 0.025quant   0.5quant
    beta1 for 0poisson  observations -0.6652305 0.2027633  -1.051043 -0.6696299
    beta2 for 0poisson  observations -1.3740854 0.3968563  -2.199100 -1.3592715
                                     0.975quant       mode
    beta1 for 0poisson  observations -0.2529683 -0.6890783
    beta2 for 0poisson  observations -0.6398767 -1.2909843

``` r
knitr::kable(compare(list(ZIP1 = fits$ZIP1, `0poisson` = fit_0poisson)), digits = 1)
```

|          |    mlik |   WAIC | log score | failures |
|:---------|--------:|-------:|----------:|---------:|
| ZIP1     | -1661.7 | 3262.0 |    1631.1 |        0 |
| 0poisson | -1650.1 | 3233.6 |    1616.8 |        0 |

Students of more productive mentors are less often structural zeros: ten
of the mentor’s articles lower the log odds of a structural zero by
about 1.4. The zero probability that varies improves on the constant one
of type 1, by about 30 in WAIC, but not enough to catch up with the
negative binomial models.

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
official_fits <- c(setNames(fits, c("poisson", "nbinomial", "zip0", "zip1", "zip2", "zinb0", "zinb1", "zinb2")),
                   list(hurdle_zero = hurdle_zero, hurdle_count = hurdle_count, zero_poisson = fit_0poisson))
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
forked <- with_rinla_fork(function(articles, formula, families, criteria, profile, zero_prior) {
    fits <- lapply(families, function(family) inla(formula, family = family, data = articles,
                                                    control.compute = criteria))
    names(fits) <- c("poisson", "nbinomial", "zip0", "zip1", "zip2", "zinb0", "zinb1", "zinb2")
    fits$hurdle_zero <- inla(published ~ fem + mar + kid5 + phd + ment, family = "binomial", data = articles,
                             control.compute = criteria, lincomb = profile)
    fits$hurdle_count <- inla(formula, family = "nzpoisson", data = articles[articles$art > 0, ],
                              control.compute = criteria)
    fits$zero_poisson <- inla(inla.mdata(cbind(art, E), cbind(1, ment10)) ~ fem + mar + kid5 + phd + ment,
                              family = "0poisson", data = articles, control.compute = criteria,
                              control.family = list(hyper = zero_prior))
    list(fits = fits, build = rinla_build())
}, articles = articles, formula = formula, families = families, criteria = criteria, profile = profile,
   zero_prior = zero_prior)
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

|  | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|
| poisson | 4.1e-08 | 1.5e-04 |  |
| nbinomial | 2.2e-07 | 4.2e-06 | 7.7e-09 |
| zip0 | 1.1e-07 | 1.4e-04 | 1.4e-09 |
| zip1 | -4.6e-02 | 9.0e-03 | 9.7e-03 |
| zip2 | -1.1e-03 | 3.0e-04 | 9.3e-05 |
| zinb0 | 1.5e-07 | 2.7e-06 | 6.4e-07 |
| zinb1 | -1.1e-04 | 4.2e-05 | 3.5e-04 |
| zinb2 | 2.2e-07 | 1.7e-06 | 1.4e-06 |
| hurdle_zero | 1.4e-07 | 3.1e-06 |  |
| hurdle_count | 3.9e-08 | 1.4e-04 |  |
| zero_poisson | -5.2e-02 | 1.2e-02 | 1.2e-02 |

The differences are small: up to 0.012 posterior standard deviations and
0.05 in the log marginal likelihood, for the type 1 zero-inflated
Poisson and the `0poisson` model. As refits with the official program
plus one fix show, these come from a portability bug of R-INLA’s
official macOS build ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)):
with the default `cmin = -Inf` it takes the adaptive step of the
likelihood’s finite differences that other builds take only for
`cmin = Inf`. The fix of the units of the variational Bayes correction
of the means ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
accounts for the differences of the Poisson and zero-truncated Poisson
fits, up to 1.5e-4 posterior standard deviations in their fixed effects.
The forked build’s latest fixes, of the step of the likelihoods’
curvatures ([R-INLA bug
136](https://github.com/ecorecipes/r-inla/tree/fix/136-likelihood-derivative-step-rounding-noise))
and of the variational Bayes correction’s Newton steps’ matrix ([R-INLA
bug
137](https://github.com/ecorecipes/r-inla/tree/fix/137-vb-mean-correction-hessian-never-updated)),
move its fits by less than 1e-5 posterior standard deviations, and its
log marginal likelihoods by less than 1e-6.

## Summary

In this vignette we:

1.  Wrote the articles of 915 PhD students from brinla to a CSV file.
2.  Fitted Poisson and negative binomial models and their zero-inflated
    and hurdle versions of types 0, 1 and 2, and looked at their zero
    probabilities.
3.  Compared the models by marginal likelihood, WAIC, CPOs and the
    numbers of zeros they predict.
4.  Fitted a hurdle whose zeros have their own linear predictor, as a
    logistic and a zero-truncated Poisson model, and drew the
    probability of publishing nothing.
5.  Fitted a zero-inflated Poisson whose zero probability depends on a
    covariate, with `0poisson` and `inla.mdata()`.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

</div>

<div id="ref-lambert1992zero" class="csl-entry">

Lambert, Diane. 1992. “Zero-Inflated Poisson Regression, with an
Application to Defects in Manufacturing.” *Technometrics* 34 (1): 1–14.
<https://doi.org/10.2307/1269547>.

</div>

<div id="ref-long1990origins" class="csl-entry">

Long, J. Scott. 1990. “The Origins of Sex Differences in Science.”
*Social Forces* 68 (4): 1297–316. <https://doi.org/10.2307/2579146>.

</div>

<div id="ref-mullahy1986specification" class="csl-entry">

Mullahy, John. 1986. “Specification and Testing of Some Modified Count
Data Models.” *Journal of Econometrics* 33 (3): 341–65.
<https://doi.org/10.1016/0304-4076(86)90002-3>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-perepolkin2026zip" class="csl-entry">

Perepolkin, Dmytro, and Finn Lindgren. 2026. *ZIP and ZAP Models*.
Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/zip_zap_models.html>.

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

<div id="ref-rustand2026bayesian" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Krainski, and Håvard Rue. 2026.
*Bayesian Survival, Longitudinal, and Joint Models with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781003646822>.

</div>

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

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

<div id="ref-zeileis2008regression" class="csl-entry">

Zeileis, Achim, Christian Kleiber, and Simon Jackman. 2008. “Regression
Models for Count Data in R.” *Journal of Statistical Software* 27 (8):
1–25. <https://doi.org/10.18637/jss.v027.i08>.

</div>

</div>
