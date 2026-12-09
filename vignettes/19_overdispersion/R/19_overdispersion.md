# Overdispersed counts, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The negative binomial model](#the-negative-binomial-model)
  - [The dispersion parameters](#the-dispersion-parameters)
- [Comparing the models](#comparing-the-models)
- [The negative binomial as a Poisson-gamma
  mixture](#the-negative-binomial-as-a-poisson-gamma-mixture)
- [A PC prior for the size](#a-pc-prior-for-the-size)
- [Salmonella: overdispersion in a
  dose–response](#salmonella-overdispersion-in-a-doseresponse)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

The variance of a Poisson count equals its mean. Counts often vary more
than that, because the units differ in ways that the covariates do not
capture: they are **overdispersed**. A Poisson model of overdispersed
counts understates the uncertainty of its coefficients, and predicts too
few zeros and too few large counts. The usual remedies replace the
Poisson by a distribution with an extra dispersion parameter, or add a
random effect to each observation’s linear predictor (Wang et al. 2018,
ch. 4). With mean $\mu_i = \exp(\eta_i)$ and
$\eta_i = \mathbf{x}_i^\top \boldsymbol\beta$:

| Model | R-INLA | Variance |
|:---|:---|:---|
| Poisson | `poisson` | $\mu$ |
| negative binomial, size $n$ | `nbinomial` | $\mu (1 + \mu/n)$ |
| Poisson mixed over a gamma effect with mean 1 and variance $1/\tau$ | `poisson` with `control.mix` | $\mu (1 + \mu/\tau)$ |
| generalised Poisson, dispersion $\phi$ | `gpoisson` | $\mu (1 + \phi)^2$ |
| gamma-count, shape $\alpha$ | `gammacount` | overdispersed for $\alpha < 1$ |
| Poisson with an observation-level effect $u_i \sim N(0, \sigma^2)$ | `poisson` with `f(obs, model = "iid")` | $\mu + \mu^2 (e^{\sigma^2} - 1)$ |

The negative binomial is a Poisson whose mean is multiplied by a gamma
random variable for each observation, the generalised Poisson (Consul
and Jain 1973) has a variance proportional to the mean, and the
gamma-count model (Winkelmann 1995) counts events whose waiting times
are gamma distributed, which can also be underdispersed ($\alpha > 1$).
The vignette follows Wang et al. (2018, ch. 4), whose horseshoe crab
data come from Brockmann (1996), and the overdispersed dose–response of
Breslow (1984), an example of WinBUGS (Lunn et al. 2000). The models are
fitted with integrated nested Laplace approximations (INLA, Rue et al.
2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and R
(R Core Team 2026), with figures drawn by ggplot2 (Wickham 2016). The
[Julia vignette](../19_overdispersion.qmd) fits the same models with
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

Female horseshoe crabs come ashore to spawn with an attached male, and
other males, the satellites, cluster around some of them (Brockmann
1996). The data record the number of satellites of 173 females, with the
female’s colour (`color`, 1 light to 4 dark), the condition of her spine
(`spine`, 1 both good to 3 both worn or broken), the width of her
carapace (cm) and her weight (kg). They are distributed with brinla
(Faraway et al. 2023), the R package of Wang et al. (2018), under the
GNU General Public License, so they are not part of this repository:
this vignette reads them from brinla’s repository, at a fixed commit,
and writes the CSV file that the Julia vignette reads (render this
vignette first). In brinla the columns `WEIGHT` and `WIDTH` hold, as
their ranges show, the width and the weight; the CSV file names them
accordingly. The model of Wang et al. (2018, ch. 4) uses the column
`WIDTH`, the weight.

``` r
brinla <- "https://raw.githubusercontent.com/julianfaraway/brinla/80c4ea33c4319f194d9212e8b9dfde34396be662"
connection <- url(paste0(brinla, "/data/crab.rda"), "rb")
compressed <- readBin(connection, "raw", 1e7)
close(connection)
load(rawConnection(memDecompress(compressed, "unknown")))
sapply(crab[c("WEIGHT", "WIDTH")], range)
```

         WEIGHT WIDTH
    [1,]   21.0   1.2
    [2,]   33.5   5.2

``` r
write.csv(data.frame(color = as.integer(as.character(crab$COLOR)), spine = as.integer(as.character(crab$SPINE)),
                     width = crab$WEIGHT, weight = crab$WIDTH, satellites = crab$SATELLITES),
          "../crab.csv", row.names = FALSE)
crab <- read.csv("../crab.csv")
crab$color <- factor(crab$color)
crab$spine <- factor(crab$spine)
head(crab)
```

      color spine width weight satellites
    1     2     3  28.3   3.05          8
    2     3     3  26.0   2.60          4
    3     3     3  25.6   2.15          0
    4     4     2  21.0   1.85          0
    5     2     3  29.0   3.00          1
    6     1     2  25.0   2.30          3

``` r
c(mean = mean(crab$satellites), variance = var(crab$satellites), zeros = sum(crab$satellites == 0))
```

         mean  variance     zeros 
     2.919075  9.912018 62.000000 

The variance of the counts is more than three times their mean, and 62
of the 173 females have no satellites at all.

## The model

The models share the linear predictor of Wang et al. (2018, ch. 4):

$$\log \mu_i = \beta_0 + \beta_{\text{color}(i)} + \beta_{\text{spine}(i)} + \beta_w\, \text{weight}_i,$$

with treatment contrasts for colour and spine. The fixed effects have
R-INLA’s default priors, and each dispersion parameter its default
prior: a penalised complexity (PC) prior (Simpson et al. 2017) for the
negative binomial’s size, discussed below, and for the gamma-count’s
shape and the mixture’s precision.

## Fitting the models

`control.compute` asks for WAIC and the conditional predictive ordinates
(CPOs) used to compare the models below. The mixture is a Poisson
likelihood with `control.mix` in `control.family`; the observation-level
effect is an `iid` effect indexed by the observation.

``` r
crab$obs <- seq_len(nrow(crab))
formula <- satellites ~ color + spine + weight
criteria <- list(waic = TRUE, cpo = TRUE)
fits <- list(
    Poisson = inla(formula, family = "poisson", data = crab, control.compute = criteria),
    `negative binomial` = inla(formula, family = "nbinomial", data = crab, control.compute = criteria),
    `Poisson-gamma mixture` = inla(formula, family = "poisson", data = crab, control.compute = criteria,
                                   control.family = list(control.mix = list(model = "loggamma"))),
    `generalised Poisson` = inla(formula, family = "gpoisson", data = crab, control.compute = criteria),
    `gamma-count` = inla(formula, family = "gammacount", data = crab, control.compute = criteria),
    `observation-level effect` = inla(update(formula, . ~ . + f(obs, model = "iid")), family = "poisson",
                                      data = crab, control.compute = criteria))
summary(fits$`negative binomial`)
```

    Time used:
        Pre = 8.94, Running = 4.65, Post = 2.29, Total = 15.9 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -0.309 0.576     -1.442   -0.309      0.821 -0.309   0
    color2      -0.340 0.379     -1.086   -0.340      0.402 -0.340   0
    color3      -0.612 0.415     -1.428   -0.611      0.201 -0.611   0
    color4      -0.589 0.473     -1.520   -0.589      0.340 -0.589   0
    spine2      -0.234 0.379     -0.979   -0.234      0.510 -0.234   0
    spine3       0.033 0.244     -0.447    0.034      0.513  0.034   0
    weight       0.702 0.177      0.354    0.701      1.052  0.701   0

    Model hyperparameters:
                                                           mean    sd 0.025quant
    size for the nbinomial observations (1/overdispersion) 1.02 0.186      0.713
                                                           0.5quant 0.975quant
    size for the nbinomial observations (1/overdispersion)     1.00       1.44
                                                            mode
    size for the nbinomial observations (1/overdispersion) 0.968

    Watanabe-Akaike information criterion (WAIC) ...: 761.78
    Effective number of parameters .................: 7.88

    Marginal log-Likelihood:  -409.89 
    CPO, PIT is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### The negative binomial model

``` r
fits$`negative binomial`$summary.fixed
```

                       mean        sd 0.025quant    0.5quant 0.975quant        mode
    (Intercept) -0.30945973 0.5756931 -1.4416095 -0.30908190  0.8205746 -0.30907358
    color2      -0.34047897 0.3785565 -1.0861212 -0.33983639  0.4015118 -0.33983740
    color3      -0.61151615 0.4146119 -1.4280115 -0.61083989  0.2011387 -0.61083995
    color4      -0.58908504 0.4733933 -1.5201204 -0.58872981  0.3399336 -0.58872958
    spine2      -0.23432893 0.3792077 -0.9793456 -0.23422158  0.5100865 -0.23421898
    spine3       0.03345719 0.2443546 -0.4470898  0.03364155  0.5129565  0.03364143
    weight       0.70167899 0.1774605  0.3544947  0.70115032  1.0518555  0.70114783
                         kld
    (Intercept) 7.332182e-09
    color2      8.321675e-09
    color3      7.531438e-09
    color4      6.818294e-09
    spine2      4.371661e-09
    spine3      6.323028e-09
    weight      9.468052e-09

A female heavier by 1 kg has about twice as many satellites, a factor of
about $e^{0.70} \approx 2.0$; darker females have fewer, but the
intervals of colour and spine include zero. The size $n$ is about 1, so
the variance is about $\mu + \mu^2$: far more than the Poisson’s.

### The dispersion parameters

Each model’s dispersion parameter, with its posterior mean and 95%
credible interval:

``` r
dispersion <- do.call(rbind, lapply(names(fits)[-1], function(k) {
    h <- fits[[k]]$summary.hyperpar
    data.frame(model = k, parameter = rownames(h), mean = h$mean, lower = h$`0.025quant`,
               upper = h$`0.975quant`, row.names = NULL)
}))
knitr::kable(dispersion, digits = 3)
```

| model | parameter | mean | lower | upper |
|:---|:---|---:|---:|---:|
| negative binomial | size for the nbinomial observations (1/overdispersion) | 1.023 | 0.713 | 1.439 |
| Poisson-gamma mixture | Precision for the LogGamma mix | 0.974 | 0.679 | 1.369 |
| generalised Poisson | Overdispersion for gpoisson | 1.102 | 0.775 | 1.540 |
| gamma-count | Alpha parameter for Gammacount observations | 0.131 | 0.058 | 0.218 |
| observation-level effect | Precision for obs | 1.023 | 0.654 | 1.530 |

The Poisson-gamma mixture’s precision is close to the negative
binomial’s size, as it should be (see below), though their default
priors differ. The generalised Poisson’s dispersion, about 1.1, makes
the variance about $4.4\mu$; the gamma-count’s shape, about 0.13, is far
below 1; and the observation-level effects have a precision of about 1,
a standard deviation of about 1 on the log scale.

## Comparing the models

The log marginal likelihood, WAIC (Watanabe 2010; Gelman et al. 2014)
and the logarithmic score of the CPOs,
$-\sum_i \log \pi(y_i \mid \mathbf{y}_{-i})$ (Held et al. 2010), with
the number of CPOs that R-INLA flags as unreliable; smaller WAIC and
scores are better:

``` r
criteria_table <- t(sapply(fits, function(fit) {
    c(mlik = unname(fit$mlik[1, 1]), WAIC = fit$waic$waic, p_WAIC = fit$waic$p.eff, `log score` = -sum(log(fit$cpo$cpo)),
      failures = sum(fit$cpo$failure > 0))
}))
knitr::kable(criteria_table, digits = 1)
```

|                          |   mlik |  WAIC | p_WAIC | log score | failures |
|:-------------------------|-------:|------:|-------:|----------:|---------:|
| Poisson                  | -487.8 | 935.8 |   22.3 |     468.4 |        0 |
| negative binomial        | -409.5 | 761.8 |    7.9 |     381.0 |        0 |
| Poisson-gamma mixture    | -407.5 | 761.5 |    7.7 |     380.9 |        0 |
| generalised Poisson      | -399.8 | 751.9 |    9.2 |     381.5 |        0 |
| gamma-count              | -406.6 | 763.4 |    9.0 |     387.1 |        0 |
| observation-level effect | -418.9 | 694.6 |   90.4 |    3517.4 |      171 |

Every overdispersed model beats the Poisson by far, by 69 to 88 in the
log marginal likelihood and, the observation-level effect apart, by
about 170 to 185 in WAIC. Among them the generalised Poisson has the
best marginal likelihood and WAIC, by about 7 to 10 and 10 to 12, while
by R-INLA’s CPOs the negative binomial, the mixture and the generalised
Poisson have nearly the same logarithmic score, and the gamma-count a
worse one. R-INLA’s official build flags none of these CPOs (its forked
build flags one, see “Official and forked R-INLA”), but some are wrong,
as the Julia vignette’s refits without each observation show: the
generalised Poisson’s CPO of the 7 satellites of crab 165 is 200 times
too small, and the gamma-count’s, from probabilities that R-INLA clamps
at $2^{-23}$, are biased (see [model
criteria](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/inla/#Model-criteria)).
With the Julia vignette’s refits their logarithmic scores are 376.4 and
382.3: the generalised Poisson is the best by this criterion too.
`inla.cpo`, which should refit them, cannot: in R-INLA’s default compact
mode its refits keep the observation ([R-INLA bug
095](https://github.com/ecorecipes/r-inla/tree/fix/095-inla-cpo-compact-mode)).
The observation-level effect is not comparable on WAIC: each count
dominates its own effect, so its WAIC conditions on it. Its CPOs,
computed from the fit to all the data, fail (R-INLA’s official build
flags 171 of them, its forked build all 173); [vignette
09](../../09_model_criteria/R/09_model_criteria.qmd) explains why. Its
marginal likelihood, which is valid, is the worst of the overdispersed
models.

<a href="#fig-frequencies" class="quarto-xref">Figure 1</a> compares the
numbers of females with each count of satellites with those the Poisson
and negative binomial models predict at the posterior means of the
$\mu_i$ (and the posterior median of the size): the Poisson predicts
about a quarter of the zeros observed, 15 of 62, too many small counts
and too few large ones; the negative binomial predicts about 48 zeros.

``` r
counts <- 0:15
mu_poisson <- fits$Poisson$summary.fitted.values$mean
mu_nb <- fits$`negative binomial`$summary.fitted.values$mean
size <- fits$`negative binomial`$summary.hyperpar$`0.5quant`
frequencies <- data.frame(count = counts, observed = sapply(counts, function(k) sum(crab$satellites == k)),
                          Poisson = sapply(counts, function(k) sum(dpois(k, mu_poisson))),
                          `negative binomial` = sapply(counts, function(k) sum(dnbinom(k, size = size, mu = mu_nb))),
                          check.names = FALSE)
predicted <- rbind(data.frame(count = counts, model = "Poisson", frequency = frequencies$Poisson),
                   data.frame(count = counts, model = "negative binomial",
                              frequency = frequencies$`negative binomial`))
ggplot(frequencies, aes(count, observed)) +
    geom_col(fill = "grey80") +
    geom_point(aes(count, frequency, shape = model), data = predicted, size = 2) +
    scale_shape_manual(values = c(Poisson = 1, `negative binomial` = 2)) +
    labs(x = "satellites", y = "females", shape = NULL) +
    theme_minimal()
round(frequencies[1:6, ], 1)
```

      count observed Poisson negative binomial
    1     0       62    15.1              47.6
    2     1       16    32.0              33.2
    3     2        9    37.2              23.5
    4     3       19    32.1              16.8
    5     4       19    23.1              12.2
    6     5       15    14.8               9.0

<div id="fig-frequencies">

![](19_overdispersion_files/figure-commonmark/fig-frequencies-1.svg)

Figure 1: Numbers of females with each count of satellites (bars), and
those predicted by the Poisson (circles) and negative binomial
(triangles) models.

</div>

## The negative binomial as a Poisson-gamma mixture

`control.mix` mixes a likelihood over a random effect added to each
observation’s linear predictor, and integrates the effect out
numerically. With `model = "loggamma"` the effect is the logarithm of a
gamma variable with mean 1 and precision $\tau$, so a Poisson becomes a
negative binomial with size $\tau$. With the negative binomial’s prior
for $\tau$, a PC prior with $\lambda = 7$, the two fits agree but for
the error of the numerical integration:

``` r
mixture <- inla(formula, family = "poisson", data = crab,
                control.family = list(control.mix = list(model = "loggamma",
                                                         hyper = list(prec = list(prior = "pc.mgamma", param = 7)))))
rbind(`negative binomial` = fits$`negative binomial`$summary.hyperpar[, c("mean", "sd", "0.5quant")],
      mixture = mixture$summary.hyperpar[, c("mean", "sd", "0.5quant")])
```

                          mean        sd  0.5quant
    negative binomial 1.022680 0.1861632 1.0038540
    mixture           1.016091 0.1838383 0.9976501

``` r
max(abs(mixture$summary.fixed$mean - fits$`negative binomial`$summary.fixed$mean) /
        fits$`negative binomial`$summary.fixed$sd)
```

    [1] 0.01556335

Unlike an observation-level `iid` effect, the mixture keeps the effect
inside the likelihood, so its CPOs and WAIC are those of an ordinary
likelihood.

## A PC prior for the size

R-INLA’s default prior for the negative binomial’s size $n$ is the PC
prior `pc.mgamma` (Simpson et al. 2017). Its base model is the Poisson,
$a = 1/n = 0$, where $a$ is the variance of the gamma mixing effect; the
prior penalises the distance from it at rate $\lambda$, 7 by default.
`inla.pc.qgamma()` gives its quantiles for $a$: half its mass is below
0.01, and 95% below 0.18.

``` r
inla.pc.qgamma(c(0.5, 0.95), lambda = 7)
```

    [1] 0.009733999 0.176841884

The data overrule it
(<a href="#fig-overdispersion" class="quarto-xref">Figure 2</a>): the
posterior of $a$ lies around 1, in the prior’s far tail. Yet the prior
still pulls a little towards the Poisson: with $\lambda = 1$, a prior
much less sure of the Poisson, the posterior of the size moves from
about 1.02 to about 0.91, about half a posterior standard deviation:

``` r
weak <- inla(formula, family = "nbinomial", data = crab,
             control.family = list(hyper = list(theta = list(prior = "pc.mgamma", param = 1))))
rbind(`lambda = 7` = fits$`negative binomial`$summary.hyperpar[, c("mean", "0.025quant", "0.975quant")],
      `lambda = 1` = weak$summary.hyperpar[, c("mean", "0.025quant", "0.975quant")])
```

                    mean 0.025quant 0.975quant
    lambda = 7 1.0226797  0.7129620   1.439406
    lambda = 1 0.9062716  0.6279289   1.279274

``` r
a <- seq(0.01, 2.5, length.out = 300)
internal <- fits$`negative binomial`$internal.marginals.hyperpar[[1]]
overdispersion <- rbind(data.frame(a = a, density = inla.dmarginal(-log(a), internal) / a, kind = "posterior"),
                        data.frame(a = a, density = inla.pc.dgamma(a, lambda = 7), kind = "prior"))
ggplot(overdispersion, aes(a, density, linetype = kind)) +
    geom_line() +
    scale_linetype_manual(values = c(posterior = "solid", prior = "dashed")) +
    labs(x = "overdispersion a = 1/n", y = "density", linetype = NULL) +
    theme_minimal()
```

<div id="fig-overdispersion">

![](19_overdispersion_files/figure-commonmark/fig-overdispersion-1.svg)

Figure 2: Posterior (solid) and PC prior with $\lambda = 7$ (dashed) of
the overdispersion $a = 1/n$ of the negative binomial model.

</div>

## Salmonella: overdispersion in a dose–response

Breslow (1984) analysed the numbers of revertant colonies of salmonella
on three plates at each of six doses of quinoline (µg per plate), with
the dose–response
$\log \mu_i = \alpha + \beta \log(\text{dose}_i + 10) + \gamma\, \text{dose}_i / 1000$,
and found the counts overdispersed. WinBUGS’s version adds an
observation-level effect (Lunn et al. 2000). R-INLA’s `Salm` has the
data, which `export_data.R` writes with $\log(\text{dose} + 10)$
(`ldose`):

``` r
salm <- read.csv("../salm.csv")
salm$dose1000 <- salm$dose / 1000
salm_formula <- y ~ ldose + dose1000
salm_fits <- list(
    Poisson = inla(salm_formula, family = "poisson", data = salm),
    `negative binomial` = inla(salm_formula, family = "nbinomial", data = salm),
    `observation-level effect` = inla(update(salm_formula, . ~ . + f(rand, model = "iid")), family = "poisson",
                                      data = salm))
t(sapply(salm_fits, function(fit) {
    s <- fit$summary.fixed
    c(beta = s["ldose", "mean"], beta_sd = s["ldose", "sd"], gamma = s["dose1000", "mean"],
      gamma_sd = s["dose1000", "sd"], mlik = unname(fit$mlik[1, 1]))
}))
```

                                  beta    beta_sd      gamma  gamma_sd      mlik
    Poisson                  0.3209716 0.05700004 -1.0203016 0.2452108 -82.18668
    negative binomial        0.3125498 0.09373394 -0.9768601 0.4132698 -76.68425
    observation-level effect 0.3143495 0.08806280 -0.9871038 0.3877034 -81.46164

Both overdispersed models give $\beta$ and $\gamma$ posterior standard
deviations about 1.5 to 1.7 times the Poisson’s, with similar means:
ignoring the overdispersion would overstate how precisely the
dose–response is known. The negative binomial’s log marginal likelihood
is about 5.5 above the Poisson’s, the observation-level effect’s only
about 0.7.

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
official_fits <- c(setNames(fits, c("poisson", "nbinomial", "mix", "gpoisson", "gammacount", "iid")),
                   list(mixture_pc7 = mixture, nbinomial_weak = weak),
                   setNames(salm_fits, c("salm_poisson", "salm_nbinomial", "salm_iid")))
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
forked <- with_rinla_fork(function(crab, salm, formula, salm_formula, criteria) {
    mix <- function(hyper = NULL) list(control.mix = c(list(model = "loggamma"), if (!is.null(hyper)) list(hyper = hyper)))
    fits <- list(
        poisson = inla(formula, family = "poisson", data = crab, control.compute = criteria),
        nbinomial = inla(formula, family = "nbinomial", data = crab, control.compute = criteria),
        mix = inla(formula, family = "poisson", data = crab, control.compute = criteria, control.family = mix()),
        gpoisson = inla(formula, family = "gpoisson", data = crab, control.compute = criteria),
        gammacount = inla(formula, family = "gammacount", data = crab, control.compute = criteria),
        iid = inla(update(formula, . ~ . + f(obs, model = "iid")), family = "poisson", data = crab,
                   control.compute = criteria),
        mixture_pc7 = inla(formula, family = "poisson", data = crab,
                           control.family = mix(list(prec = list(prior = "pc.mgamma", param = 7)))),
        nbinomial_weak = inla(formula, family = "nbinomial", data = crab,
                              control.family = list(hyper = list(theta = list(prior = "pc.mgamma", param = 1)))),
        salm_poisson = inla(salm_formula, family = "poisson", data = salm),
        salm_nbinomial = inla(salm_formula, family = "nbinomial", data = salm),
        salm_iid = inla(update(salm_formula, . ~ . + f(rand, model = "iid")), family = "poisson", data = salm))
    list(fits = fits, build = rinla_build())
}, crab = crab, salm = salm, formula = formula, salm_formula = salm_formula, criteria = criteria)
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
| poisson | 5.5e-08 | 6.4e-07 |  |
| nbinomial | 1.5e-06 | 4.2e-05 | 3.2e-08 |
| mix | 2.0e-05 | 3.8e-05 | 2.8e-08 |
| gpoisson | -6.7e-02 | 2.6e-02 | 1.6e-02 |
| gammacount | 3.8e-06 | 1.6e-04 | 7.6e-07 |
| iid | -1.2e-07 | 2.5e-04 | 2.8e-08 |
| mixture_pc7 | -3.7e-04 | 4.5e-05 | 6.3e-07 |
| nbinomial_weak | 2.3e-06 | 5.2e-05 | 4.3e-08 |
| salm_poisson | -5.1e-10 | 3.1e-08 |  |
| salm_nbinomial | -5.2e-05 | 3.8e-05 | 3.4e-05 |
| salm_iid | -2.0e-07 | 3.4e-07 | 1.5e-05 |

The differences are small but for the generalised Poisson, up to 0.026
posterior standard deviations and 0.07 in the log marginal likelihood.
Fits with the official program plus single fixes, and with the forked
build before its latest fixes, show which fixes explain them:

- a portability bug of R-INLA’s official macOS build ([R-INLA bug
  054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)):
  with the default `cmin = -Inf` it takes the adaptive step of the
  likelihood’s finite differences that other builds take only for
  `cmin = Inf`. It accounts for the differences of the generalised
  Poisson, and for those of the mixtures’ log marginal likelihoods, up
  to $4 \times 10^{-4}$;
- the fixes of the variational Bayes correction of the means, of its
  units ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
  and of its Newton steps’ matrix, which the official program forms
  before the iterations and never updates ([R-INLA bug
  137](https://github.com/ecorecipes/r-inla/tree/fix/137-vb-mean-correction-hessian-never-updated)),
  account for those of the other models’ fixed effects, up to
  $2.5 \times 10^{-4}$ posterior standard deviations;
- the fixes of the step of the likelihoods’ curvatures ([R-INLA bug
  136](https://github.com/ecorecipes/r-inla/tree/fix/136-likelihood-derivative-step-rounding-noise))
  and of the skewness correction of the hyperparameters’ standard
  deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
  account for the rest, below $4 \times 10^{-5}$ posterior standard
  deviations in the hyperparameters and $6 \times 10^{-5}$ in the log
  marginal likelihoods.

The forked build also flags the CPOs whose leave-one-out density the
regularisation of its division by the likelihood shapes ([R-INLA bug
138](https://github.com/ecorecipes/r-inla/tree/fix/138-cpo-regularised-density-bump-unflagged)),
and keeps their values. The numbers of CPO failures of the two builds:

``` r
crab_fits <- c("poisson", "nbinomial", "mix", "gpoisson", "gammacount", "iid")
sapply(crab_fits, function(k) {
    c(official = sum(official_fits[[k]]$cpo$failure > 0), forked = sum(forked$fits[[k]]$cpo$failure > 0))
})
```

             poisson nbinomial mix gpoisson gammacount iid
    official       0         0   0        0          0 171
    forked         0         0   0        1          0 173

The forked build flags the generalised Poisson’s CPO of crab 165, 200
times too small, and all those of the observation-level effect. It does
not flag the gamma-count’s, whose bias comes from the clamped
probabilities rather than from the division.

## Summary

In this vignette we:

1.  Wrote the horseshoe crab data from brinla to a CSV file, with the
    width and weight named correctly.
2.  Fitted Poisson, negative binomial, Poisson-gamma mixture,
    generalised Poisson, gamma-count and observation-level effect models
    to the numbers of satellites.
3.  Compared them by marginal likelihood, WAIC and CPOs, and by the
    frequencies of the counts they predict.
4.  Showed that `control.mix` with a log-gamma effect reproduces the
    negative binomial, and looked at the PC prior of its size.
5.  Fitted the overdispersed dose–response of the salmonella assay.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-breslow1984extra" class="csl-entry">

Breslow, N. E. 1984. “Extra-Poisson Variation in Log-Linear Models.”
*Applied Statistics* 33 (1): 38–44. <https://doi.org/10.2307/2347661>.

</div>

<div id="ref-brockmann1996satellite" class="csl-entry">

Brockmann, H. Jane. 1996. “Satellite Male Groups in Horseshoe Crabs,
Limulus Polyphemus.” *Ethology* 102 (1): 1–21.
<https://doi.org/10.1111/j.1439-0310.1996.tb01099.x>.

</div>

<div id="ref-consul1973generalization" class="csl-entry">

Consul, P. C., and G. C. Jain. 1973. “A Generalization of the Poisson
Distribution.” *Technometrics* 15 (4): 791–99.
<https://doi.org/10.1080/00401706.1973.10489112>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

</div>

<div id="ref-gelman2014understanding" class="csl-entry">

Gelman, Andrew, Jessica Hwang, and Aki Vehtari. 2014. “Understanding
Predictive Information Criteria for Bayesian Models.” *Statistics and
Computing* 24 (6): 997–1016.
<https://doi.org/10.1007/s11222-013-9416-2>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

</div>

<div id="ref-lunn2000winbugs" class="csl-entry">

Lunn, David J., Andrew Thomas, Nicky Best, and David Spiegelhalter.
2000. “WinBUGS - a Bayesian Modelling Framework: Concepts, Structure,
and Extensibility.” *Statistics and Computing* 10 (4): 325–37.
<https://doi.org/10.1023/A:1008929526011>.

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

<div id="ref-winkelmann1995duration" class="csl-entry">

Winkelmann, Rainer. 1995. “Duration Dependence and Dispersion in
Count-Data Models.” *Journal of Business & Economic Statistics* 13 (4):
467–74. <https://doi.org/10.1080/07350015.1995.10524620>.

</div>

</div>
