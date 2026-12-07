# Gamma, log-normal, beta and Tweedie responses, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The gamma model](#the-gamma-model)
  - [Gamma or log-normal?](#gamma-or-log-normal)
- [Beta regression](#beta-regression)
  - [The precision’s prior](#the-precisions-prior)
  - [Comparing the models](#comparing-the-models)
- [The simplex distribution](#the-simplex-distribution)
- [Zeros and ones in proportions](#zeros-and-ones-in-proportions)
- [Amounts with exact zeros: the Tweedie
  family](#amounts-with-exact-zeros-the-tweedie-family)
- [Posterior predictive checks](#posterior-predictive-checks)
- [An inverse Gaussian family](#an-inverse-gaussian-family)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Continuous responses are often positive, proportions, or amounts with
exact zeros, and a Gaussian likelihood suits none of them. Generalized
linear models (McCullagh and Nelder 1989) give them likelihoods of their
own, with a mean $\mu_i$ linked to a linear predictor,

$$y_i \sim F(\mu_i, \theta), \qquad g(\mu_i) = \eta_i = \beta_0 + \sum_j \beta_j x_{ij},$$

where $\theta$ holds the family’s other parameters, and the link $g$ is
the logarithm for positive responses and the logit for proportions.
R-INLA’s families for such responses include:

| Response | R-INLA | Mean | Variance | Hyperparameters |
|:---|:---|:---|:---|:---|
| positive | `gamma` | $\mu$ | $\mu^2/\phi$ | precision $\phi$ |
| positive | `lognormal` | $e^{\eta + 1/(2\tau)}$ | $(e^{1/\tau} - 1)\, E(y)^2$ | precision $\tau$ of $\log y$ |
| in $(0, 1)$ | `beta` | $\mu$ | $\mu(1 - \mu)/(1 + \phi)$ | precision $\phi$ |
| in $(0, 1)$ | `simplex` | $\mu$ | see below | precision $\tau$ |
| in $[0, 1]$ | `beta` with `beta.censor.value`, `obeta` | see below |  | precision, cut-points |
| zero or positive | `tweedie` | $\mu$ | $\phi \mu^p$ | power $1 < p < 2$, dispersion $\phi$ |

The vignette follows Wang et al. (2018, ch. 4), whose examples are the
resistivity of silicon wafers (Myers and Montgomery 1997), with a gamma
model, and the yield of gasoline from crude oil (Prater 1956), with the
beta regression of Ferrari and Cribari-Neto (2004). It adds the simplex
distribution (Barndorff-Nielsen and Jørgensen 1991), proportions with
exact zeros and ones, censored or from the ordered beta distribution of
Kubinec (2023), the Tweedie distribution (Jørgensen 1987; Dunn and Smyth
2005) for amounts with exact zeros, such as daily rainfall (Dunn 2004),
and posterior predictive checks (Rubin 1984; Gelman et al. 1996). The
models are fitted with integrated nested Laplace approximations (INLA,
Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et al.
2023) and R (R Core Team 2026), with maximum likelihood fits from R’s
`glm` and betareg (Cribari-Neto and Zeileis 2010) for comparison, and
figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../22_continuous_families.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl, and an inverse Gaussian model
that R-INLA lacks.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(betareg)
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

Myers and Montgomery (1997) give the resistivity (`resist`) of 16
silicon wafers from a $2^4$ factorial experiment, in four factors of
their manufacture (`x1` to `x4`) at a low and a high level. The data are
distributed with brinla (Faraway et al. 2023), the R package of Wang et
al. (2018), and with faraway (Faraway 2016), under the GNU General
Public License, so they are not part of this repository: this vignette
reads them from brinla’s repository, at a fixed commit, and writes the
CSV file that the Julia vignette reads (render this vignette first),
with the factors’ levels coded 0 (`-`) and 1 (`+`).

``` r
brinla <- "https://raw.githubusercontent.com/julianfaraway/brinla/80c4ea33c4319f194d9212e8b9dfde34396be662"
connection <- url(paste0(brinla, "/data/wafer.rda"), "rb")
compressed <- readBin(connection, "raw", 1e7)
close(connection)
load(rawConnection(memDecompress(compressed, "unknown")))
write.csv(data.frame(lapply(wafer[c("x1", "x2", "x3", "x4")], function(x) as.integer(x == "+")),
                     resist = wafer$resist),
          "../wafer.csv", row.names = FALSE)
wafer <- read.csv("../wafer.csv")
head(wafer)
```

      x1 x2 x3 x4 resist
    1  0  0  0  0  193.4
    2  1  0  0  0  247.6
    3  0  1  0  0  168.2
    4  1  1  0  0  205.0
    5  0  0  1  0  303.4
    6  1  0  1  0  339.9

Prater (1956) measured the proportion of crude oil converted to gasoline
(`yield`) in 32 runs. The ten crude oils (`batch`) differ in their
gravity (`gravity`, degrees API), vapour pressure (`pressure`, lbf/in²)
and the temperature at which 10% of the crude has vaporised (`temp10`,
°F), and each was distilled to several end points, the temperature at
which all the gasoline has vaporised (`temp`, °F). The data come with
betareg (Cribari-Neto and Zeileis 2010), also under the GPL, and this
vignette writes them to a CSV file in the same way.

``` r
data(GasolineYield, package = "betareg")
write.csv(data.frame(GasolineYield[c("yield", "gravity", "pressure", "temp10", "temp")],
                     batch = as.integer(GasolineYield$batch)),
          "../gasoline.csv", row.names = FALSE)
gasoline <- read.csv("../gasoline.csv")
gasoline$batch <- factor(gasoline$batch)
head(gasoline)
```

      yield gravity pressure temp10 temp batch
    1 0.122    50.8      8.6    190  205     1
    2 0.223    50.8      8.6    190  275     1
    3 0.347    50.8      8.6    190  345     1
    4 0.457    50.8      8.6    190  407     1
    5 0.080    40.8      3.5    210  218     2
    6 0.131    40.8      3.5    210  273     2

Two simulated datasets complete the examples. The first holds 300
proportions, such as the plant cover of quadrats, drawn from a beta
distribution with logit mean $-0.5 + 2.5 z_i$ and precision 3, and
recorded to two decimals, so that values below 0.005 read as 0 and
values above 0.995 as 1. The second holds 400 days of rainfall (mm),
drawn from a Tweedie distribution with log mean $1 + 2 x_i$, power 1.6
and dispersion 5, and recorded to 0.1 mm.

``` r
cover <- read.csv("../cover.csv")
c(zeros = sum(cover$y == 0), ones = sum(cover$y == 1))
```

    zeros  ones 
       31     2 

``` r
rain <- read.csv("../rain.csv")
c(dry = sum(rain$y == 0), mean = mean(rain$y), max = max(rain$y))
```

          dry      mean       max 
    148.00000   8.36875 103.60000 

``` r
ggplot(rain, aes(y, fill = ifelse(y == 0, "dry", "wet"))) +
    geom_histogram(binwidth = 2, boundary = 0, colour = "grey30") +
    scale_fill_manual(values = c(dry = "grey20", wet = "grey75")) +
    labs(x = "rainfall (mm)", y = "days", fill = NULL) +
    theme_minimal()
```

<div id="fig-rain">

![](22_continuous_families_files/figure-commonmark/fig-rain-1.svg)

Figure 1: The simulated daily rainfall, in bins of 2 mm, with the dry
days at zero.

</div>

The rainfall has a spike of dry days at zero and a long right tail
(<a href="#fig-rain" class="quarto-xref">Figure 1</a>). A gamma or
log-normal model cannot take the zeros, and separate models for whether
it rains and how much would split what one distribution can describe.

## The model

The **gamma** density with mean $\mu$ and precision $\phi$ is

$$\pi(y) = \frac{1}{\Gamma(\phi)} \left(\frac{\phi}{\mu}\right)^{\phi} y^{\phi - 1} e^{-\phi y/\mu}, \qquad y > 0,$$

so that its coefficient of variation is $1/\sqrt{\phi}$ whatever the
mean. In the **log-normal** model, $\log y \sim N(\eta, 1/\tau)$: the
linear predictor is the mean of $\log y$, and $e^{\eta}$ is the median
of $y$. The **beta** density with mean $\mu$ and precision $\phi$ is

$$\pi(y) = \frac{y^{\mu\phi - 1} (1 - y)^{(1 - \mu)\phi - 1}}{B(\mu\phi, (1 - \mu)\phi)}, \qquad 0 < y < 1,$$

and the **simplex** density (Barndorff-Nielsen and Jørgensen 1991) with
mean $\mu$ and precision $\tau$ is

$$\pi(y) = \sqrt{\frac{\tau}{2\pi \{y(1 - y)\}^3}} \exp\left\{-\frac{\tau (y - \mu)^2}{2 y (1 - y) \mu^2 (1 - \mu)^2}\right\}, \qquad 0 < y < 1.$$

A **Tweedie** variable (Jørgensen 1987; Zhang 2013) with mean $\mu$,
power $1 < p < 2$ and dispersion $\phi$ is a sum of
$N \sim \text{Poisson}(\lambda)$ gamma variables, with
$\lambda = \mu^{2 - p}/\{\phi (2 - p)\}$, shape $(2 - p)/(p - 1)$ and
scale $\phi (p - 1) \mu^{p - 1}$: it is zero with probability
$e^{-\lambda}$, and its variance is $\phi \mu^p$. Its density has no
closed form; R-INLA sums a series for it (Dunn and Smyth 2005).

The priors are R-INLA’s defaults: normal with precision 0.001 for the
coefficients, a flat prior for the intercept, and for the
hyperparameters gamma priors on the gamma’s precision (shape 1, rate
0.01), the log-normal’s and the simplex’s (shape 1, rate
$5 \times 10^{-5}$), and the beta’s (shape 1, rate 0.1). The Tweedie’s
power has a normal prior with standard deviation 0.1 on
$\text{logit}(p - 1)$, and its dispersion a gamma prior with shape and
rate 100, so with mean 1 and standard deviation 0.1. Some of these are
informative, as we will see.

## Fitting the models

The wafers’ gamma and log-normal models, with the criteria used to
compare them below: the marginal likelihood, DIC (Spiegelhalter et al.
2002), WAIC (Watanabe 2010) and the conditional predictive ordinates
(CPOs) (Held et al. 2010).

``` r
formula <- resist ~ x1 + x2 + x3 + x4
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
fit_gamma <- inla(formula, family = "gamma", data = wafer, control.compute = criteria)
fit_lognormal <- inla(formula, family = "lognormal", data = wafer, control.compute = criteria)
```

## Results

### The gamma model

``` r
columns <- c("mean", "sd", "0.025quant", "0.975quant")
fit_gamma$summary.fixed[, columns]
```

                       mean         sd   0.025quant  0.975quant
    (Intercept)  5.44750220 0.06466946  5.319301866  5.57667342
    x1           0.12115466 0.05631329  0.009097262  0.23321266
    x2          -0.30048308 0.05632787 -0.412569343 -0.18839591
    x3           0.17978681 0.05642433  0.067508105  0.29206541
    x4          -0.05756486 0.05633074 -0.169656939  0.05452792

The second factor at its high level lowers the resistivity by about 26%
($e^{-0.30}$), the first and third raise it by about 13% and 20%, and
the fourth makes no clear difference. Maximum likelihood gives the same
estimates, with slightly smaller standard errors, as it plugs in an
estimate of the dispersion:

``` r
ml_gamma <- glm(formula, family = Gamma(link = "log"), data = wafer)
cbind(coef(summary(ml_gamma))[, 1:2], fit_gamma$summary.fixed[, c("mean", "sd")])
```

                   Estimate Std. Error        mean         sd
    (Intercept)  5.44552359 0.05856466  5.44750220 0.06466946
    x1           0.12115306 0.05238183  0.12115466 0.05631329
    x2          -0.30048525 0.05238183 -0.30048308 0.05632787
    x3           0.17978788 0.05238183  0.17978681 0.05642433
    x4          -0.05756659 0.05238183 -0.05756486 0.05633074

The dispersion $1/\phi$, the squared coefficient of variation, has
posterior mean 0.013, against `glm`’s moment estimate of 0.011:

``` r
dispersion <- inla.tmarginal(function(phi) 1 / phi, fit_gamma$marginals.hyperpar[[1]])
unlist(inla.zmarginal(dispersion, silent = TRUE))[c("mean", "quant0.025", "quant0.975")]
```

           mean  quant0.025  quant0.975 
    0.013009045 0.005818261 0.028323731 

``` r
summary(ml_gamma)$dispersion
```

    [1] 0.01097542

### Gamma or log-normal?

The log-normal model gives nearly the same coefficients, as $\log y$
then has a constant variance, much as $y$ has a constant coefficient of
variation in the gamma model. The criteria, the marginal likelihood
being larger and the others smaller for the better model:

``` r
mlik <- function(fit) unname(fit$mlik[1, 1])
compare <- function(fits) {
    data.frame(model = names(fits), mlik = sapply(fits, mlik),
               DIC = sapply(fits, function(fit) fit$dic$dic), WAIC = sapply(fits, function(fit) fit$waic$waic),
               log_score = sapply(fits, function(fit) -sum(log(fit$cpo$cpo))), row.names = NULL)
}
fit_lognormal$summary.fixed[, columns]
```

                       mean         sd  0.025quant  0.975quant
    (Intercept)  5.44048347 0.05890691  5.32325715  5.55770975
    x1           0.12277119 0.05268792  0.01792075  0.22762145
    x2          -0.29985444 0.05268792 -0.40470459 -0.19500389
    x3           0.17843698 0.05268792  0.07358651  0.28328721
    x4          -0.05614567 0.05268792 -0.16099599  0.04870472

``` r
compare(list(gamma = fit_gamma, lognormal = fit_lognormal))
```

          model      mlik      DIC     WAIC log_score
    1     gamma  -99.8626 154.0319 153.6723  77.39111
    2 lognormal -104.2727 153.7724 154.2798  77.89680

The log-normal family’s likelihood is that of $y$. A Gaussian model of
$\log y$ gives the same posterior, but its marginal likelihood is that
of $\log y$, larger by the log of the Jacobian, $\sum_i \log y_i$:

``` r
fit_log <- inla(log(resist) ~ x1 + x2 + x3 + x4, family = "gaussian", data = wafer)
c(gaussian_of_log = mlik(fit_log), lognormal = mlik(fit_lognormal),
  difference = mlik(fit_log) - mlik(fit_lognormal), sum_log_y = sum(log(wafer$resist)))
```

    gaussian_of_log       lognormal      difference       sum_log_y 
          -17.66399      -104.27270        86.60871        86.60940 

DIC, WAIC and the CPOs cannot tell the two models apart, but the
marginal likelihood prefers the gamma model by about 4.4. That comes
from the priors: the log-normal’s precision has a much vaguer default
prior (mean 20,000) than the gamma’s (mean 100), and the marginal
likelihood penalises the vaguer one. With the gamma’s prior on both
precisions, which play the same part (each about the inverse of the
squared coefficient of variation), the two models are equally good:

``` r
same_prior <- list(prec = list(prior = "loggamma", param = c(1, 0.01)))
fit_lognormal_same <- inla(formula, family = "lognormal", data = wafer, control.compute = criteria,
                           control.family = list(hyper = same_prior))
compare(list(gamma = fit_gamma, lognormal = fit_lognormal_same))
```

          model      mlik      DIC     WAIC log_score
    1     gamma -99.86260 154.0319 153.6723  77.39111
    2 lognormal -99.92807 154.2439 153.9686  77.58314

## Beta regression

Wang et al. (2018) fit the gasoline yields with all four covariates, and
then with the two temperatures, which have the smaller DIC; Ferrari and
Cribari-Neto (2004) fit them with the batch and the end point:

``` r
fit_beta <- function(formula, hyper = NULL) {
    inla(formula, family = "beta", data = gasoline, control.compute = criteria,
         control.family = list(hyper = hyper))
}
formulas <- list(full = yield ~ gravity + pressure + temp10 + temp, temperatures = yield ~ temp10 + temp,
                 batch = yield ~ batch + temp)
fits_beta <- lapply(formulas, fit_beta)
fits_beta$temperatures$summary.fixed[, columns]
```

                       mean           sd   0.025quant  0.975quant
    (Intercept) -1.78285901 0.3670055986 -2.503002876 -1.05533986
    temp10      -0.01347049 0.0014643167 -0.016335165 -0.01055860
    temp         0.01054912 0.0008167824  0.008917472  0.01213921

``` r
fits_beta$temperatures$summary.hyperpar[, columns]
```

                                                      mean       sd 0.025quant
    precision parameter for the beta observations 93.16771 23.49249   53.06509
                                                  0.975quant
    precision parameter for the beta observations   144.6702

A higher end point raises the yield: 10 °F more raise its odds by about
11% ($e^{10 \times 0.0105}$). Crudes that vaporise at lower temperatures
(smaller `temp10`) yield more.

### The precision’s prior

The posterior mean of the precision is about 93, but maximum likelihood
puts it at 237, with a standard error of 59:

``` r
ml_temperatures <- betareg(yield ~ temp10 + temp, data = gasoline)
summary(ml_temperatures)$coefficients
```

    $mean
                   Estimate   Std. Error   z value     Pr(>|z|)
    (Intercept) -1.80789748 0.2239545132  -8.07261 6.881103e-16
    temp10      -0.01361174 0.0009095002 -14.96617 1.221513e-50
    temp         0.01067698 0.0005196972  20.54462 8.598352e-94

    $precision
          Estimate Std. Error  z value     Pr(>|z|)
    (phi) 237.0845   59.22688 4.002988 6.254735e-05

R-INLA’s default prior for the precision, exponential with mean 10, is
informative here: it pulls the precision down, which widens the
posteriors of the coefficients by about half. An exponential prior with
mean 1000 lets the data speak, and the posteriors then agree with
maximum likelihood:

``` r
vague_precision <- list(phi = list(prior = "loggamma", param = c(1, 0.001)))
fits_vague <- lapply(formulas, fit_beta, hyper = vague_precision)
fits_vague$temperatures$summary.fixed[, columns]
```

                       mean           sd   0.025quant  0.975quant
    (Intercept) -1.80741153 0.2394670960 -2.278267080 -1.33329315
    temp10      -0.01362444 0.0009526192 -0.015493942 -0.01173461
    temp         0.01068612 0.0005326871  0.009626102  0.01172814

``` r
fits_vague$temperatures$summary.hyperpar[, columns]
```

                                                      mean      sd 0.025quant
    precision parameter for the beta observations 226.7731 57.4088   128.7882
                                                  0.975quant
    precision parameter for the beta observations   352.6415

### Comparing the models

The prior also changes which model is best:

``` r
with_precision <- function(fits, prior) {
    cbind(prior = prior, compare(fits), precision = sapply(fits, function(fit) fit$summary.hyperpar$mean),
          row.names = NULL)
}
rbind(with_precision(fits_beta, "default"), with_precision(fits_vague, "vague"))
```

        prior        model      mlik       DIC      WAIC log_score precision
    1 default         full 25.595745 -127.4312 -130.6933 -65.25871  89.11899
    2 default temperatures 39.722131 -131.7842 -133.8119 -66.88400  93.16771
    3 default        batch  5.956012 -119.5268 -126.0688 -62.34306  86.63082
    4   vague         full 34.441768 -139.0569 -139.4060 -69.43131 222.32886
    5   vague temperatures 49.037214 -141.7833 -141.5762 -70.69950 226.77314
    6   vague        batch 16.474801 -143.4083 -143.6850 -70.00571 310.20619

Under the default prior, the model with the two temperatures has the
smallest DIC and WAIC, as Wang et al. (2018) found, and the batch model
the largest. With the vague prior, the batch model’s precision rises to
about 310 (maximum likelihood: 440), and it has the smallest DIC and
WAIC, as in Ferrari and Cribari-Neto (2004). The marginal likelihood
still prefers the model with two temperatures, as it penalises the nine
batch coefficients’ vague priors.

``` r
summary(betareg(yield ~ batch + temp, data = gasoline))$coefficients$precision
```

          Estimate Std. Error  z value     Pr(>|z|)
    (phi) 440.2784   110.0256 4.001599 6.291596e-05

## The simplex distribution

The simplex distribution is another family for proportions, whose
variance depends on the mean differently from the beta’s. With the two
temperatures:

``` r
fit_simplex <- inla(yield ~ temp10 + temp, family = "simplex", data = gasoline, control.compute = criteria)
fit_simplex$summary.fixed[, columns]
```

                       mean           sd  0.025quant  0.975quant
    (Intercept) -1.75167603 0.2517574810 -2.24867784 -1.25489508
    temp10      -0.01620887 0.0012212282 -0.01861330 -0.01379265
    temp         0.01236418 0.0006916481  0.01099523  0.01372543

``` r
compare(list(beta = fits_vague$temperatures, simplex = fit_simplex))
```

        model     mlik       DIC      WAIC log_score
    1    beta 49.03721 -141.7833 -141.5762 -70.69950
    2 simplex 33.13382 -123.4380 -119.2505 -58.94317

The coefficients agree in sign and roughly in size, but the beta model
fits these data much better, by about 16 in the log marginal likelihood
and 22 in WAIC.

## Zeros and ones in proportions

The beta and simplex densities are zero or infinite at exactly 0 and 1,
so the 31 zeros and 2 ones of the simulated proportions break them. A
common workaround moves every value slightly towards 1/2 (Smithson and
Verkuilen 2006), which changes the data. Here the zeros and ones are
values below 0.005 or above 0.995 rounded by the recording, so a better
model **censors** them: `beta.censor.value = 0.005` makes each
$y \le 0.005$ contribute $P(Y \le 0.005)$, and each $y \ge 0.995$
contribute $P(Y \ge 0.995)$, to the likelihood. The **ordered beta**
distribution of Kubinec (2023) (`obeta`) instead gives exact zeros and
ones their own probabilities, through two cut-points $k_1 < k_2$ on the
linear predictor: $P(y = 0) = 1 - \text{logit}^{-1}(\eta - k_1)$,
$P(y = 1) = \text{logit}^{-1}(\eta - k_2)$, and a beta density in
between.

``` r
fit_censored <- inla(y ~ z, family = "beta", data = cover, control.family = list(beta.censor.value = 0.005),
                     control.compute = criteria)
fit_censored$summary.fixed[, columns]
```

                      mean         sd 0.025quant 0.975quant
    (Intercept) -0.5985422 0.06057334 -0.7166947 -0.4791025
    z            2.4850420 0.12481773  2.2379415  2.7274159

``` r
fit_censored$summary.hyperpar[, columns]
```

                                                      mean        sd 0.025quant
    precision parameter for the beta observations 3.455532 0.2878782   2.916315
                                                  0.975quant
    precision parameter for the beta observations   4.043915

The censored beta model’s estimates are within two posterior standard
deviations of the coefficients, $-0.5$ and 2.5, and of the precision, 3,
used to simulate the data.

``` r
fit_obeta <- inla(y ~ z, family = "obeta", data = cover, control.compute = criteria)
fit_obeta$summary.fixed[, columns]
```

                      mean         sd 0.025quant 0.975quant
    (Intercept) -0.4807821 0.05936703  -0.596900  -0.364146
    z            2.2175188 0.12180470   1.978607   2.455537

``` r
fit_obeta$summary.hyperpar[, columns]
```

                                                              mean        sd
    precision parameter for the obeta observations       3.9204568 0.3178096
    offset location-parameter for the obeta observations 0.5078638 0.2010277
    offset width-parameter for the obeta observations    3.8401870 0.2385167
                                                         0.025quant 0.975quant
    precision parameter for the obeta observations        3.3313311  4.5817966
    offset location-parameter for the obeta observations  0.1157361  0.9072498
    offset width-parameter for the obeta observations     3.3910320  4.3297727

``` r
compare(list(censored = fit_censored, obeta = fit_obeta))
```

         model     mlik        DIC       WAIC log_score
    1 censored 66.57171 -147.47260 -147.06927 -73.53500
    2    obeta 30.01302  -87.14394  -87.24883 -43.64094

In the ordered beta model, the coefficients describe the mean of the
values strictly between 0 and 1, and its slope is smaller. Its
likelihood is comparable with the censored model’s, as both give
probabilities to the zeros and ones and densities to the other values,
and the censored model is much better, by about 37 in the log marginal
likelihood: its zeros and ones are those of a beta variable, rounded.
The ordered beta suits zeros and ones that are outcomes of their own,
such as answers at the ends of a slider.

## Amounts with exact zeros: the Tweedie family

The rainfall has 148 dry days among its 400. With R-INLA’s default
priors and with vaguer ones, a normal prior with standard deviation 1 on
$\text{logit}(p - 1)$ and an exponential prior with mean 100 on the
dispersion (`config = TRUE` keeps what posterior samples need):

``` r
criteria_samples <- c(criteria, config = TRUE)
fit_tweedie_default <- inla(y ~ x, family = "tweedie", data = rain, control.compute = criteria_samples)
vague_tweedie <- list(p = list(prior = "normal", param = c(0, 1)), phi = list(prior = "loggamma", param = c(1, 0.01)))
fit_tweedie <- inla(y ~ x, family = "tweedie", data = rain, control.compute = criteria_samples,
                    control.family = list(hyper = vague_tweedie))
with_priors <- function(table, priors) {
    cbind(priors = priors, name = rownames(table), table[, columns], row.names = NULL)
}
rbind(with_priors(fit_tweedie_default$summary.fixed, "default"), with_priors(fit_tweedie$summary.fixed, "vague"))
```

       priors        name     mean        sd 0.025quant 0.975quant
    1 default (Intercept) 1.088367 0.1275977  0.8381472   1.338586
    2 default           x 1.838500 0.2063733  1.4338039   2.243203
    3   vague (Intercept) 1.087752 0.1779322  0.7387753   1.436736
    4   vague           x 1.842383 0.2910404  1.2715688   2.413221

``` r
rbind(with_priors(fit_tweedie_default$summary.hyperpar, "default"), with_priors(fit_tweedie$summary.hyperpar, "vague"))
```

       priors                             name     mean          sd 0.025quant
    1 default          p parameter for Tweedie 1.616440 0.003886505   1.611300
    2 default Dispersion parameter for Tweedie 3.039941 0.009310285   3.020579
    3   vague          p parameter for Tweedie 1.666621 0.003797058   1.661669
    4   vague Dispersion parameter for Tweedie 5.315192 0.019483399   5.285439
      0.975quant
    1   1.625690
    2   3.058850
    3   1.675650
    4   5.361427

``` r
c(default = mlik(fit_tweedie_default), vague = mlik(fit_tweedie))
```

      default     vague 
    -1321.715 -1173.110 

The coefficients are close to the 1 and 2 used to simulate the data. The
default prior on the dispersion, with mean 1 and standard deviation 0.1,
holds it near 3, where the vaguer prior lets it reach about 5.3, near
the 5 used to simulate the data; the log marginal likelihood is about
150 smaller under the default priors, a sign that they conflict with the
data. (These posteriors of $p$ and $\phi$ differ between R-INLA’s
builds; see “Official and forked R-INLA”.)

## Posterior predictive checks

A **posterior predictive check** (Rubin 1984; Gelman et al. 1996)
compares a statistic of the data with its distribution over replicate
data drawn from the posterior predictive distribution: a statistic far
in the tail of that distribution points to a feature of the data that
the model misses. For the rainfall, the number of dry days is such a
statistic. A day is dry when its Poisson number of rain events is zero,
so each replicate needs only that number, drawn for each day from a
joint posterior sample of the linear predictor and the hyperparameters:

``` r
dry_days <- function(fit, n = 1000) {
    samples <- inla.posterior.sample(n, fit, seed = 1)
    sapply(samples, function(s) {
        mu <- exp(s$latent[startsWith(rownames(s$latent), "Predictor:")])
        p <- s$hyperpar[["p parameter for Tweedie"]]
        phi <- s$hyperpar[["Dispersion parameter for Tweedie"]]
        sum(rpois(length(mu), mu^(2 - p) / (phi * (2 - p))) == 0)
    })
}
set.seed(1)
replicates <- rbind(data.frame(priors = "default", dry = dry_days(fit_tweedie_default)),
                    data.frame(priors = "vague", dry = dry_days(fit_tweedie)))
observed <- sum(rain$y == 0)
do.call(rbind, lapply(split(replicates$dry, replicates$priors), function(dry) {
    c(quantile(dry, c(0.025, 0.5, 0.975)), p_value = mean(dry >= observed))
}))
```

            2.5% 50% 97.5% p_value
    default   50  66    84   0.000
    vague    114 137   164   0.204

``` r
ggplot(replicates, aes(dry, fill = priors)) +
    geom_histogram(binwidth = 3, position = "identity", alpha = 0.5) +
    geom_vline(xintercept = observed, linetype = "dashed") +
    labs(x = "dry days", y = "replicates", fill = "priors") +
    theme_minimal()
```

<div id="fig-ppc">

![](22_continuous_families_files/figure-commonmark/fig-ppc-1.svg)

Figure 2: The numbers of dry days in 1,000 replicates from the posterior
predictive distributions of the Tweedie models with R-INLA’s default
priors and with vaguer ones, and the observed number (dashed).

</div>

The model with the default priors predicts far too few dry days: its
dispersion is too small, so its expected numbers of rain events
$\lambda_i$ are too large. None of its replicates has as many dry days
as the data, while the model with the vaguer priors predicts about as
many (<a href="#fig-ppc" class="quarto-xref">Figure 2</a>). The check
needs no other model to compare with; the marginal likelihoods above
told the same story.

## An inverse Gaussian family

The inverse Gaussian distribution (Folks and Chhikara 1978), with
variance $\mu^3/\lambda$, is a common GLM family for positive responses,
but R-INLA does not have it: a new likelihood there must be written in C
(`family = "cloglike"`). The [Julia
vignette](../22_continuous_families.qmd) defines it with
IntegratedNestedLaplaceApproximation.jl’s `Family`, from
Distributions.jl’s inverse Gaussian distribution, and compares it with
the gamma and log-normal models of the wafers.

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
official_fits <- c(list(gamma = fit_gamma, lognormal = fit_lognormal, lognormal_same = fit_lognormal_same),
                   setNames(fits_beta, paste0("beta_", names(fits_beta))),
                   setNames(fits_vague, paste0("beta_vague_", names(fits_vague))),
                   list(simplex = fit_simplex, beta_censored = fit_censored, obeta = fit_obeta,
                        tweedie_default = fit_tweedie_default, tweedie = fit_tweedie))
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
forked <- with_rinla_fork(function(wafer, gasoline, cover, rain, formula, formulas, criteria, same_prior,
                                   vague_precision, vague_tweedie) {
    beta <- function(formula, hyper = NULL) {
        inla(formula, family = "beta", data = gasoline, control.compute = criteria,
             control.family = list(hyper = hyper))
    }
    criteria_samples <- c(criteria, config = TRUE)
    fits <- list(gamma = inla(formula, family = "gamma", data = wafer, control.compute = criteria),
                 lognormal = inla(formula, family = "lognormal", data = wafer, control.compute = criteria),
                 lognormal_same = inla(formula, family = "lognormal", data = wafer, control.compute = criteria,
                                       control.family = list(hyper = same_prior)))
    fits <- c(fits, setNames(lapply(formulas, beta), paste0("beta_", names(formulas))),
              setNames(lapply(formulas, beta, hyper = vague_precision), paste0("beta_vague_", names(formulas))))
    fits$simplex <- inla(yield ~ temp10 + temp, family = "simplex", data = gasoline, control.compute = criteria)
    fits$beta_censored <- inla(y ~ z, family = "beta", data = cover, control.compute = criteria,
                               control.family = list(beta.censor.value = 0.005))
    fits$obeta <- inla(y ~ z, family = "obeta", data = cover, control.compute = criteria)
    fits$tweedie_default <- inla(y ~ x, family = "tweedie", data = rain, control.compute = criteria_samples)
    fits$tweedie <- inla(y ~ x, family = "tweedie", data = rain, control.compute = criteria_samples,
                         control.family = list(hyper = vague_tweedie))
    list(fits = fits, build = rinla_build())
}, wafer = wafer, gasoline = gasoline, cover = cover, rain = rain, formula = formula, formulas = formulas,
   criteria = criteria, same_prior = same_prior, vague_precision = vague_precision, vague_tweedie = vague_tweedie)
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

|  | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|
| gamma | 4.4e-08 | 7.2e-09 | 1.4e-08 |
| lognormal | 2.0e-09 | 5.2e-10 | 6.2e-10 |
| lognormal_same | -1.5e-09 | 3.1e-10 | 2.0e-10 |
| beta_full | 4.1e-07 | 1.1e-02 | 3.4e-07 |
| beta_temperatures | -3.3e-07 | 6.7e-03 | 1.9e-07 |
| beta_batch | -3.3e-07 | 3.0e-02 | 3.2e-07 |
| beta_vague_full | -8.0e-06 | 7.1e-03 | 2.8e-07 |
| beta_vague_temperatures | -1.0e-07 | 4.4e-03 | 2.7e-07 |
| beta_vague_batch | 4.5e-07 | 2.1e-02 | 4.4e-07 |
| simplex | -2.0e-06 | 9.5e-03 | 4.6e-09 |
| beta_censored | -4.9e-03 | 2.7e-03 | 1.2e-03 |
| obeta | -2.1e-03 | 1.2e-03 | 7.0e-04 |
| tweedie_default | -1.3e+01 | 5.5e-02 | 4.5e+00 |
| tweedie | -1.7e+01 | 1.2e-01 | 5.1e+00 |

The Tweedie fits differ most, by up to 5 posterior standard deviations
in the power and the dispersion and by 13 to 17 in the log marginal
likelihood:

``` r
cbind(build = rep(c("official", "forked"), each = 4),
      rbind(with_priors(fit_tweedie_default$summary.hyperpar, "default"),
            with_priors(fit_tweedie$summary.hyperpar, "vague"),
            with_priors(forked$fits$tweedie_default$summary.hyperpar, "default"),
            with_priors(forked$fits$tweedie$summary.hyperpar, "vague")))
```

         build  priors                             name     mean          sd
    1 official default          p parameter for Tweedie 1.616440 0.003886505
    2 official default Dispersion parameter for Tweedie 3.039941 0.009310285
    3 official   vague          p parameter for Tweedie 1.666621 0.003797058
    4 official   vague Dispersion parameter for Tweedie 5.315192 0.019483399
    5   forked default          p parameter for Tweedie 1.546470 0.015605826
    6   forked default Dispersion parameter for Tweedie 3.151512 0.113928041
    7   forked   vague          p parameter for Tweedie 1.546726 0.023526644
    8   forked   vague Dispersion parameter for Tweedie 5.534710 0.310554352
      0.025quant 0.975quant
    1   1.611300   1.625690
    2   3.020579   3.058850
    3   1.661669   1.675650
    4   5.285439   5.361427
    5   1.515578   1.577006
    6   2.934927   3.383450
    7   1.500326   1.592897
    8   4.950826   6.173208

The official build’s series for the Tweedie density drops its largest
terms for small amounts, so that its log-density of the smaller
rainfalls is too small, by up to tens of nats, at the powers and
dispersions that the forked build finds ([R-INLA bug
003](https://github.com/ecorecipes/r-inla/tree/fix/003-tweedie-series-drops-largest-terms)).
Its posteriors move to larger powers, where the series is right, and are
much too narrow. The forked build puts the power at about 1.55 under
both priors, and the dispersion at about 5.5 under the vaguer ones. Its
fix is the only one that touches the Tweedie likelihood, and none of the
builds of the official program with one of the other fixes changes these
fits. The other differences are small: up to 0.03 posterior standard
deviations for the beta and simplex models, from the fix of the units of
the variational Bayes correction of the means ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)),
and up to 0.003 for the censored and ordered beta models, from a
portability bug of R-INLA’s official macOS build ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)):
with the default `cmin = -Inf` it takes the adaptive step of the
likelihood’s finite differences that other builds take only for
`cmin = Inf`. The gamma and log-normal fits differ by less than 2e-8
posterior standard deviations, mostly through the fix of a stale
starting value of the skewness correction ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).
Refits with the official program plus one fix show these.

## Summary

In this vignette we:

1.  Wrote the wafers’ resistivity from brinla and the gasoline yields
    from betareg to CSV files, and read simulated proportions and
    rainfall.
2.  Fitted gamma and log-normal models of the resistivity, compared them
    with maximum likelihood, and saw that their marginal likelihoods
    differ only through their priors.
3.  Fitted beta regressions of the gasoline yields, found R-INLA’s
    default prior for the precision informative, and saw a vaguer prior
    change the choice of model.
4.  Compared the beta with the simplex distribution.
5.  Fitted proportions with exact zeros and ones by censoring, and with
    the ordered beta distribution.
6.  Fitted the Tweedie distribution to rainfall with dry days, and
    checked it with posterior predictive replicates of the number of dry
    days, which exposed the default priors.
7.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-barndorffnielsen1991some" class="csl-entry">

Barndorff-Nielsen, O. E., and B. Jørgensen. 1991. “Some Parametric
Models on the Simplex.” *Journal of Multivariate Analysis* 39 (1):
106–16. <https://doi.org/10.1016/0047-259X(91)90008-P>.

</div>

<div id="ref-cribarineto2010beta" class="csl-entry">

Cribari-Neto, Francisco, and Achim Zeileis. 2010. “Beta Regression in
R.” *Journal of Statistical Software* 34 (2): 1–24.
<https://doi.org/10.18637/jss.v034.i02>.

</div>

<div id="ref-dunn2004occurrence" class="csl-entry">

Dunn, Peter K. 2004. “Occurrence and Quantity of Precipitation Can Be
Modelled Simultaneously.” *International Journal of Climatology* 24
(10): 1231–39. <https://doi.org/10.1002/joc.1063>.

</div>

<div id="ref-dunn2005series" class="csl-entry">

Dunn, Peter K., and Gordon K. Smyth. 2005. “Series Evaluation of Tweedie
Exponential Dispersion Model Densities.” *Statistics and Computing* 15
(4): 267–80. <https://doi.org/10.1007/s11222-005-4070-y>.

</div>

<div id="ref-faraway2016extending" class="csl-entry">

Faraway, Julian J. 2016. *Extending the Linear Model with R: Generalized
Linear, Mixed Effects and Nonparametric Regression Models, Second
Edition*. 2nd ed. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781315382722>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

</div>

<div id="ref-ferrari2004beta" class="csl-entry">

Ferrari, Silvia, and Francisco Cribari-Neto. 2004. “Beta Regression for
Modelling Rates and Proportions.” *Journal of Applied Statistics* 31
(7): 799–815. <https://doi.org/10.1080/0266476042000214501>.

</div>

<div id="ref-folks1978inverse" class="csl-entry">

Folks, J. L., and R. S. Chhikara. 1978. “The Inverse Gaussian
Distribution and Its Statistical Application—a Review.” *Journal of the
Royal Statistical Society: Series B (Methodological)* 40 (3): 263–75.
<https://doi.org/10.1111/j.2517-6161.1978.tb01039.x>.

</div>

<div id="ref-gelman1996posterior" class="csl-entry">

Gelman, Andrew, Xiao-Li Meng, and Hal Stern. 1996. “Posterior Predictive
Assessment of Model Fitness via Realized Discrepancies.” *Statistica
Sinica* 6 (4): 733–807.
<https://www3.stat.sinica.edu.tw/statistica/j6n4/j6n41/j6n41.htm>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

</div>

<div id="ref-jorgensen1987exponential" class="csl-entry">

Jørgensen, Bent. 1987. “Exponential Dispersion Models.” *Journal of the
Royal Statistical Society: Series B (Methodological)* 49 (2): 127–45.
<https://doi.org/10.1111/j.2517-6161.1987.tb01685.x>.

</div>

<div id="ref-kubinec2023ordered" class="csl-entry">

Kubinec, Robert. 2023. “Ordered Beta Regression: A Parsimonious,
Well-Fitting Model for Continuous Data with Lower and Upper Bounds.”
*Political Analysis* 31 (4): 519–36.
<https://doi.org/10.1017/pan.2022.20>.

</div>

<div id="ref-mccullagh1989generalized" class="csl-entry">

McCullagh, P., and J. A. Nelder. 1989. *Generalized Linear Models*.
Springer US. <https://doi.org/10.1007/978-1-4899-3242-6>.

</div>

<div id="ref-myers1997tutorial" class="csl-entry">

Myers, Raymond H., and Douglas C. Montgomery. 1997. “A Tutorial on
Generalized Linear Models.” *Journal of Quality Technology* 29 (3):
274–91. <https://doi.org/10.1080/00224065.1997.11979769>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-prater1956estimate" class="csl-entry">

Prater, N. H. 1956. “Estimate Gasoline Yields from Crudes.” *Petroleum
Refiner* 35 (5): 236–38.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-rubin1984bayesianly" class="csl-entry">

Rubin, Donald B. 1984. “Bayesianly Justifiable and Relevant Frequency
Calculations for the Applied Statistician.” *The Annals of Statistics*
12 (4): 1151–72. <https://doi.org/10.1214/aos/1176346785>.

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

<div id="ref-smithson2006better" class="csl-entry">

Smithson, Michael, and Jay Verkuilen. 2006. “A Better Lemon Squeezer?
Maximum-Likelihood Regression with Beta-Distributed Dependent
Variables.” *Psychological Methods* 11 (1): 54–71.
<https://doi.org/10.1037/1082-989X.11.1.54>.

</div>

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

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

<div id="ref-zhang2013likelihood" class="csl-entry">

Zhang, Yanwei. 2013. “Likelihood-Based and Bayesian Methods for Tweedie
Compound Poisson Linear Mixed Models.” *Statistics and Computing* 23
(6): 743–57. <https://doi.org/10.1007/s11222-012-9343-7>.

</div>

</div>
