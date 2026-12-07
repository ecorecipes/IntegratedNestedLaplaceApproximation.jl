# Ordinal and multinomial responses, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The models](#the-models)
  - [Proportional odds with judges](#proportional-odds-with-judges)
  - [Multinomial logit](#multinomial-logit)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [Wine bitterness](#wine-bitterness)
  - [Cut points and class
    probabilities](#cut-points-and-class-probabilities)
  - [The prior of the cut points](#the-prior-of-the-cut-points)
  - [Choices](#choices)
- [The multinomial–Poisson
  transformation](#the-multinomialpoisson-transformation)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

An **ordinal** response falls in one of $K$ ordered classes, such as a
rating from 1 to 5. The **proportional odds model** (McCullagh 1980)
treats it as a coarsened logistic variable: with increasing **cut
points** $\alpha_1 < \dots < \alpha_{K-1}$,

$$P(Y_i \le k) = \operatorname{logit}^{-1}(\alpha_k - \eta_i), \qquad k = 1, \dots, K - 1,$$

so a larger linear predictor $\eta_i$ moves the response to higher
classes, and $e^{\beta}$ multiplies the odds of a higher class against a
lower one at every cut point alike. The linear predictor has no
intercept, which the cut points absorb.

A **multinomial** response is a choice among unordered alternatives. The
multinomial logit model gives individual $i$ the utility
$V_{ij} = \mathbf{x}_{ij}^\top \boldsymbol\beta$ for alternative $j$ and
the choice probabilities

$$P(Y_i = j) = \frac{\exp(V_{ij})}{\sum_l \exp(V_{il})}.$$

Its likelihood is that of Poisson counts $y_{ij}$, 1 for the chosen
alternative and 0 for the others, with a free intercept $\phi_i$ for
each individual: the **multinomial–Poisson transformation** (Baker
1994),

$$y_{ij} \sim \text{Poisson}(\exp(\phi_i + V_{ij})).$$

| Model | R-INLA |
|:---|:---|
| proportional odds | `family = "pom"`, cut points as hyperparameters with a Dirichlet prior |
| multinomial logit | `family = "poisson"` with `f(id, model = "iid")` of fixed, tiny precision |

The vignette follows Rustand et al. (2026, sec. 3.8) for the
proportional odds model, applied to the wine tasting data of Randall
(1989) from the ordinal package (Christensen 2026), and the R-INLA
vignette of Serafini (2024) for the multinomial logit model, with
simulated choices. The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026;
van Niekerk et al. 2023) and R (R Core Team 2026), checked against the
conditional logistic regression of survival (Therneau 2026), with
figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../21_ordinal_multinomial.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(ordinal)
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

Nine judges rated the bitterness of wines on a scale of 1 (least) to 5
(most bitter), two bottles from each of four conditions of making them:
a cold or warm temperature during crushing (`temp`), with or without
contact of the juice with the skins (`contact`) (Randall 1989). The
ordinal package (Christensen 2026) has the 72 ratings; it is distributed
under the GNU General Public License, so the data are not part of this
repository: this vignette writes them to the CSV file that the Julia
vignette reads (render it first).

``` r
data(wine, package = "ordinal")
write.csv(data.frame(rating = as.integer(as.character(wine$rating)), temp = wine$temp, contact = wine$contact,
                     bottle = as.integer(as.character(wine$bottle)), judge = as.integer(as.character(wine$judge))),
          "../wine.csv", row.names = FALSE)
wine <- read.csv("../wine.csv")
head(wine)
```

      rating temp contact bottle judge
    1      2 cold      no      1     1
    2      3 cold      no      2     1
    3      3 cold     yes      3     1
    4      4 cold     yes      4     1
    5      4 warm      no      5     1
    6      4 warm      no      6     1

``` r
table(rating = wine$rating, condition = paste(wine$temp, wine$contact))
```

          condition
    rating cold no cold yes warm no warm yes
         1       4        1       0        0
         2       9        7       5        1
         3       5        8       8        5
         4       0        2       3        7
         5       0        0       2        5

Warm crushing and contact with the skins both make the wine more bitter:
the cold wines without contact are rated 1 to 3, the warm ones with
contact 2 to 5.

The choices are simulated by `generate_data.jl`, after Serafini (2024):
1000 individuals choose one of three alternatives, A, B and C, whose
prices (`price_A`, `price_B`, `price_C`) vary between individuals, as
does their income (`income`):

``` r
choices <- read.csv("../choices.csv")
head(choices)
```

      id income price_A price_B price_C choice
    1  1  1.977    0.83    2.96    4.00      A
    2  2  0.447    1.52    2.16    2.95      B
    3  3 -0.237    2.12    3.71    4.10      A
    4  4  0.039    1.07    2.91    4.14      B
    5  5 -0.518    2.37    3.03    3.83      A
    6  6  0.381    1.86    4.50    4.02      B

``` r
table(choices$choice)
```


      A   B   C 
    441 276 283 

## The models

### Proportional odds with judges

Each judge has a random effect $b_j$, for a tendency to rate wines more
or less bitter:

$$\eta_i = \beta_1\, \text{warm}_i + \beta_2\, \text{contact}_i + b_{j(i)}, \qquad b_j \sim N(0, \sigma_b^2).$$

The coefficients have R-INLA’s default prior, $N(0, 1000)$; the judges’
standard deviation a penalised complexity prior (Simpson et al. 2017)
with $P(\sigma_b > 3) = 0.01$, as a standard deviation of 3 on the logit
scale would be large; and the cut points R-INLA’s Dirichlet prior: the
class probabilities at $\eta = 0$ are Dirichlet with parameters 3. The
covariates are indicators, as the model has no intercept:

``` r
wine$warm <- as.integer(wine$temp == "warm")
wine$contact_yes <- as.integer(wine$contact == "yes")
```

### Multinomial logit

The utility of alternative $j$ for individual $i$ has an
**alternative-specific** covariate with a generic coefficient, the
price, and an **individual-specific** covariate with
alternative-specific coefficients, the income, plus alternative-specific
constants:

$$V_{ij} = \alpha_j + \beta\, \text{price}_{ij} + \gamma_j\, \text{income}_i,
\qquad \alpha_A = \gamma_A = 0.$$

Only differences between alternatives matter, as the probabilities are
unchanged when the same amount is added to every $V_{ij}$, so the
constants and the income’s coefficients of alternative A are zero. The
data for the Poisson model have one row per individual and alternative,
with indicators of the alternatives B and C for the constants and the
income in the column of the alternative:

``` r
alternatives <- c("A", "B", "C")
long <- data.frame(id = rep(choices$id, each = 3), alternative = rep(alternatives, nrow(choices)))
long$y <- as.integer(long$alternative == rep(choices$choice, each = 3))
long$price <- as.vector(t(as.matrix(choices[c("price_A", "price_B", "price_C")])))
income <- rep(choices$income, each = 3)
long$asc_B <- as.integer(long$alternative == "B")
long$asc_C <- as.integer(long$alternative == "C")
long$income_B <- long$asc_B * income
long$income_C <- long$asc_C * income
head(long)
```

      id alternative y price asc_B asc_C income_B income_C
    1  1           A 1  0.83     0     0    0.000    0.000
    2  1           B 0  2.96     1     0    1.977    0.000
    3  1           C 0  4.00     0     1    0.000    1.977
    4  2           A 0  1.52     0     0    0.000    0.000
    5  2           B 1  2.16     1     0    0.447    0.000
    6  2           C 0  2.95     0     1    0.000    0.447

## Fitting the models

The proportional odds model is the `pom` family, with `-1` to drop the
intercept; the Dirichlet prior’s parameter is that of its first
hyperparameter. `config = TRUE` keeps what `inla.posterior.sample()`
needs below.

``` r
judge_prior <- list(prec = list(prior = "pc.prec", param = c(3, 0.01)))
fit_wine <- inla(rating ~ -1 + warm + contact_yes + f(judge, model = "iid", hyper = judge_prior), family = "pom",
                 data = wine, control.family = list(hyper = list(theta1 = list(param = 3))),
                 control.compute = list(config = TRUE))
summary(fit_wine)
```

    Time used:
        Pre = 1.03, Running = 1.03, Post = 0.081, Total = 2.14 
    Fixed effects:
                 mean    sd 0.025quant 0.5quant 0.975quant  mode kld
    warm        2.024 0.466      1.132    2.015      2.963 2.014   0
    contact_yes 1.086 0.428      0.256    1.082      1.937 1.083   0

    Random effects:
      Name    Model
        judge IID model

    Model hyperparameters:
                          mean    sd 0.025quant 0.5quant 0.975quant   mode
    theta1 for POM      -1.946 0.530     -2.983   -1.948     -0.896 -1.956
    theta2 for POM       0.826 0.186      0.459    0.827      1.190  0.830
    theta3 for POM       0.663 0.173      0.318    0.665      0.998  0.672
    theta4 for POM       0.384 0.243     -0.110    0.388      0.848  0.409
    Precision for judge  1.784 1.786      0.279    1.261      6.506  0.674

    Marginal log-Likelihood:  -105.19 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

The multinomial logit is a Poisson model whose individual intercepts
$\phi_i$ are an `iid` effect with its log precision fixed at
$\log 10^{-6}$, so vague that the intercepts are free:

``` r
id_prior <- list(prec = list(initial = log(1e-6), fixed = TRUE))
fit_choice <- inla(y ~ -1 + price + asc_B + asc_C + income_B + income_C + f(id, model = "iid", hyper = id_prior),
                   family = "poisson", data = long)
fit_choice$summary.fixed
```

                   mean         sd 0.025quant   0.5quant 0.975quant       mode
    price    -1.0474602 0.09145279 -1.2267044 -1.0474602 -0.8682160 -1.0474602
    asc_B     0.6216608 0.11987992  0.3867005  0.6216608  0.8566211  0.6216608
    asc_C     1.5647925 0.19904985  1.1746620  1.5647925  1.9549230  1.5647925
    income_B  0.5697040 0.09008579  0.3931391  0.5697040  0.7462689  0.5697040
    income_C  1.0411107 0.09673263  0.8515183  1.0411107  1.2307032  1.0411107
                      kld
    price    9.977576e-15
    asc_B    1.582753e-15
    asc_C    4.594759e-15
    income_B 2.707080e-16
    income_C 9.057250e-15

## Results

### Wine bitterness

On the odds scale, with posterior medians and 95% credible intervals:

``` r
exp(fit_wine$summary.fixed[, c("0.5quant", "0.025quant", "0.975quant")])
```

                0.5quant 0.025quant 0.975quant
    warm        7.499345   3.101264  19.353126
    contact_yes 2.951729   1.292122   6.940263

Warm crushing multiplies the odds of a more bitter rating by about 7.5,
and contact with the skins by about 3. The judges differ: the posterior
of their standard deviation, from that of their precision,

``` r
sigma <- inla.tmarginal(function(t) exp(-t / 2), fit_wine$internal.marginals.hyperpar[["Log precision for judge"]])
unlist(inla.zmarginal(sigma, silent = TRUE)[c("mean", "quant0.025", "quant0.5", "quant0.975")])
```

          mean quant0.025   quant0.5 quant0.975 
     0.9548830  0.3945753  0.8917029  1.8822906 

has a mean of about 0.95 on the logit scale. ordinal’s `clmm()` fits the
same model by maximum likelihood, with the Laplace approximation of the
judges’ effects (Christensen 2026):

``` r
fit_clmm <- clmm(factor(rating) ~ warm + contact_yes + (1 | judge), data = wine)
clmm_estimates <- list(warm = unname(coef(fit_clmm)["warm"]), contact_yes = unname(coef(fit_clmm)["contact_yes"]),
                       judge_sd = unname(attr(VarCorr(fit_clmm)$judge, "stddev")),
                       cutpoints = I(unname(coef(fit_clmm)[1:4])))
str(clmm_estimates)
```

    List of 4
     $ warm       : num 3.06
     $ contact_yes: num 1.83
     $ judge_sd   : num 1.13
     $ cutpoints  : 'AsIs' num [1:4] -1.62366.... 1.513365.... 4.228526.... 6.088772....

``` r
jsonlite::write_json(clmm_estimates, "results_clmm.json", auto_unbox = TRUE, digits = I(17), pretty = TRUE)
```

Its estimates are larger: 3.06 for warm crushing and 1.83 for contact,
against posterior means of about 2.0 and 1.1, and 1.13 for the judges’
standard deviation. The difference comes mostly from the prior of the
cut points (see below).

### Cut points and class probabilities

The cut points are $\alpha_1 = \theta_1$ and
$\alpha_k = \alpha_{k-1} + e^{\theta_k}$, so their posteriors, and those
of the class probabilities, come from joint samples of the
hyperparameters and the coefficients. `inla.posterior.sample()` draws
4000, with seeds for reproducibility (R’s, for its choice of the
hyperparameters’ values, and its own). Its samples of the
hyperparameters are on R-INLA’s user scale, which for `pom` is
$\theta_1$ and the increments $e^{\theta_k}$, $k \ge 2$ (the summary
above shows the $\theta_k$ themselves), so the cut points are their
cumulative sums:

``` r
set.seed(1)
samples <- inla.posterior.sample(4000, fit_wine, seed = 1)
increments <- t(sapply(samples, function(s) s$hyperpar[paste0("theta", 1:4, " for POM")]))
alpha <- t(apply(increments, 1, cumsum))
beta <- inla.posterior.sample.eval(function(...) c(warm, contact_yes), samples)
rbind(mean = colMeans(alpha), sd = apply(alpha, 2, sd))
```

         theta1 for POM theta2 for POM theta3 for POM theta4 for POM
    mean     -1.9803745      0.3362359      2.2923078       3.814008
    sd        0.5193875      0.4308971      0.4981442       0.603347

The class probabilities of the four conditions, for an average judge
($b_j = 0$), are differences of the cumulative probabilities
(<a href="#fig-classes" class="quarto-xref">Figure 1</a>):

``` r
conditions <- data.frame(warm = c(0, 0, 1, 1), contact_yes = c(0, 1, 0, 1),
                         condition = c("cold, no contact", "cold, contact", "warm, no contact", "warm, contact"))
classes <- do.call(rbind, lapply(seq_len(nrow(conditions)), function(c) {
    eta <- conditions$warm[c] * beta[1, ] + conditions$contact_yes[c] * beta[2, ]
    cumulative <- cbind(plogis(alpha - eta), 1)
    p <- cumulative - cbind(0, cumulative[, -5])
    data.frame(condition = conditions$condition[c], rating = 1:5, mean = colMeans(p),
               lower = apply(p, 2, quantile, 0.025), upper = apply(p, 2, quantile, 0.975))
}))
classes$condition <- factor(classes$condition, levels = conditions$condition)
ggplot(classes, aes(rating, mean)) +
    geom_col(fill = "grey80") +
    geom_errorbar(aes(ymin = lower, ymax = upper), width = 0.2) +
    facet_wrap(~ condition, nrow = 1) +
    labs(x = "rating", y = "probability") +
    theme_minimal()
```

<div id="fig-classes">

![](21_ordinal_multinomial_files/figure-commonmark/fig-classes-1.svg)

Figure 1: Posterior means and 95% credible intervals of the
probabilities of each rating, for an average judge, under the four
conditions.

</div>

A cold wine without contact is most likely rated 2, with probability
about 0.45, and a warm wine with contact 4 or 5, about 0.34 each.

### The prior of the cut points

The Dirichlet prior with parameters $a$ acts like about $a$ extra
ratings in each class at $\eta = 0$, where 18 of the 72 ratings lie
(cold wines without contact). With $a = 3$ it pulls the class
probabilities there towards equal ones, and so the cut points together
and the coefficients towards zero. With $a = 1$, a uniform distribution
of the class probabilities, the estimates move towards `clmm()`’s:

``` r
fit_wine_flat <- inla(rating ~ -1 + warm + contact_yes + f(judge, model = "iid", hyper = judge_prior),
                      family = "pom", data = wine, control.family = list(hyper = list(theta1 = list(param = 1))))
judge_sd <- function(fit) {
    sigma <- inla.tmarginal(function(t) exp(-t / 2), fit$internal.marginals.hyperpar[["Log precision for judge"]])
    inla.zmarginal(sigma, silent = TRUE)$mean
}
rbind(`Dirichlet(3)` = c(fit_wine$summary.fixed$mean, judge_sd = judge_sd(fit_wine)),
      `Dirichlet(1)` = c(fit_wine_flat$summary.fixed$mean, judge_sd = judge_sd(fit_wine_flat)),
      clmm = c(clmm_estimates$warm, clmm_estimates$contact_yes, clmm_estimates$judge_sd))
```

                                   judge_sd
    Dirichlet(3) 2.023945 1.085948 0.954883
    Dirichlet(1) 2.611899 1.502288 1.051865
    clmm         3.062997 1.834885 1.131133

With $a = 1$ the coefficients are about 30 to 40% larger, closer to
`clmm()`’s. With 72 ratings the prior of the cut points matters, and a
check of its influence like this one is worth making.

### Choices

The posterior means and 95% credible intervals beside the values that
simulated the choices:

``` r
truth <- c(price = -1, asc_B = 0.5, asc_C = 1.5, income_B = 0.5, income_C = 1)
cbind(fit_choice$summary.fixed[, c("mean", "0.025quant", "0.975quant")], truth = truth)
```

                   mean 0.025quant 0.975quant truth
    price    -1.0474602 -1.2267044 -0.8682160  -1.0
    asc_B     0.6216608  0.3867005  0.8566211   0.5
    asc_C     1.5647925  1.1746620  1.9549230   1.5
    income_B  0.5697040  0.3931391  0.7462689   0.5
    income_C  1.0411107  0.8515183  1.2307032   1.0

Every interval holds its true value. A higher price makes an alternative
less likely, and a higher income makes B and, more so, C more likely
against A.

## The multinomial–Poisson transformation

Why the Poisson model works: given the coefficients, the Poisson
likelihood of individual $i$’s counts is maximised over $\phi_i$ at
$e^{\phi_i} = 1/\sum_l e^{V_{il}}$, which turns the Poisson
probabilities of the counts into the multinomial probabilities, up to a
constant (Baker 1994). A free $\phi_i$ needs a vague prior, here a
precision fixed at $10^{-6}$, a standard deviation of 1000. With one
choice per individual, the multinomial logit is also a conditional
logistic regression with the individuals as strata, which survival’s
`clogit()` fits by maximum likelihood (Therneau 2026); the Poisson model
reproduces its estimates and standard errors:

``` r
fit_clogit <- clogit(y ~ price + asc_B + asc_C + income_B + income_C + strata(id), data = long)
cbind(clogit = coef(fit_clogit), clogit_se = sqrt(diag(vcov(fit_clogit))),
      inla_mean = fit_choice$summary.fixed$mean, inla_sd = fit_choice$summary.fixed$sd)
```

                 clogit  clogit_se  inla_mean    inla_sd
    price    -1.0438091 0.09145750 -1.0474602 0.09145279
    asc_B     0.6192299 0.11988407  0.6216608 0.11987992
    asc_C     1.5593542 0.19905936  1.5647925 0.19904985
    income_B  0.5668843 0.09008701  0.5697040 0.09008579
    income_C  1.0359209 0.09673400  1.0411107 0.09673263

``` r
jsonlite::write_json(list(name = I(names(coef(fit_clogit))), estimate = I(unname(coef(fit_clogit))),
                          se = I(unname(sqrt(diag(vcov(fit_clogit)))))),
                     "results_clogit.json", digits = I(17), pretty = TRUE)
```

The same trick fits the conditional logistic regression of
step-selection functions, whose strata play the role of the individuals
here (see the vignette `18_conditional_logit`), and lets random effects
enter the utilities as in any Poisson model (Serafini 2024).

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
official_fits <- list(wine = fit_wine, wine_flat = fit_wine_flat, choice = fit_choice)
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
forked <- with_rinla_fork(function(wine, long, judge_prior, id_prior) {
    fits <- list(
        wine = inla(rating ~ -1 + warm + contact_yes + f(judge, model = "iid", hyper = judge_prior), family = "pom",
                    data = wine, control.family = list(hyper = list(theta1 = list(param = 3))),
                    control.compute = list(config = TRUE)),
        wine_flat = inla(rating ~ -1 + warm + contact_yes + f(judge, model = "iid", hyper = judge_prior),
                         family = "pom", data = wine, control.family = list(hyper = list(theta1 = list(param = 1)))),
        choice = inla(y ~ -1 + price + asc_B + asc_C + income_B + income_C +
                          f(id, model = "iid", hyper = id_prior),
                      family = "poisson", data = long))
    list(fits = fits, build = rinla_build())
}, wine = wine, long = long, judge_prior = judge_prior, id_prior = id_prior)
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

|           | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:----------|------------------------:|-------------------:|---------------------:|
| wine      |                -1.8e-08 |            3.2e-08 |              2.2e-07 |
| wine_flat |                 1.3e-07 |            7.3e-09 |              1.9e-07 |
| choice    |                       0 |            1.0e-05 |                      |

The differences are tiny, below 1e-5 posterior standard deviations. As
refits with the official program plus one fix show, the fix of the
skewness correction of the hyperparameters’ standard deviations ([R-INLA
bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
accounts for those of the proportional odds models, and the fix of the
units of the variational Bayes correction of the means ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
for those of the multinomial logit.

## Summary

In this vignette we:

1.  Wrote the wine ratings from the ordinal package to a CSV file, and
    read simulated choices among three alternatives.
2.  Fitted a proportional odds model of the ratings with a random judge
    effect (`pom`), with the Dirichlet prior on the cut points.
3.  Derived the cut points and the class probabilities from joint
    posterior samples, compared the fit with ordinal’s `clmm()`, and
    checked the influence of the prior of the cut points.
4.  Fitted a multinomial logit model with alternative-specific and
    individual-specific covariates as a Poisson model with free
    individual intercepts, and checked it against survival’s `clogit()`.
5.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-baker1994multinomial" class="csl-entry">

Baker, Stuart G. 1994. “The Multinomial-Poisson Transformation.” *The
Statistician* 43 (4): 495–504. <https://doi.org/10.2307/2348134>.

</div>

<div id="ref-christensen2026ordinal" class="csl-entry">

Christensen, Rune Haubo Bojesen. 2026. *Ordinal: Regression Models for
Ordinal Data*. <https://CRAN.R-project.org/package=ordinal>.

</div>

<div id="ref-mccullagh1980regression" class="csl-entry">

McCullagh, Peter. 1980. “Regression Models for Ordinal Data.” *Journal
of the Royal Statistical Society Series B: Statistical Methodology* 42
(2): 109–27. <https://doi.org/10.1111/j.2517-6161.1980.tb01109.x>.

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

<div id="ref-randall1989analysis" class="csl-entry">

Randall, J. H. 1989. “The Analysis of Sensory Data by Generalized Linear
Model.” *Biometrical Journal* 31 (7): 781–93.
<https://doi.org/10.1002/bimj.4710310703>.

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

<div id="ref-serafini2024multinomial" class="csl-entry">

Serafini, Francesco. 2024. *Multinomial Logit Models with INLA*. R-INLA
vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/multinomial.Rmd>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
