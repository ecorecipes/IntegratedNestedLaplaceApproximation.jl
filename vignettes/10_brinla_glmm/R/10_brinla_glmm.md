# Mixed models with R-INLA: reeds, reading scores, water fleas and wheezing
Simon Frost

- [A single random effect: nitrogen in
  reeds](#a-single-random-effect-nitrogen-in-reeds)
- [Longitudinal data: predicting a child’s reading
  score](#longitudinal-data-predicting-a-childs-reading-score)
- [A Poisson GLMM: water fleas and
  nitrofen](#a-poisson-glmm-water-fleas-and-nitrofen)
- [A binary GLMM with AR(1) effects: wheezing
  children](#a-binary-glmm-with-ar1-effects-wheezing-children)

This is the R companion of the [Julia vignette](../10_brinla_glmm.qmd),
which fits the same models with IntegratedNestedLaplaceApproximation.jl
and compares the results.

The examples follow the mixed-model chapters of Faraway, Wang and Yue
(2018), *Bayesian Regression Modeling with INLA*, and their script
[`glmm.R`](https://julianfaraway.github.io/brinla/scripts/glmm.R): a
Gaussian model with one random effect, a longitudinal model with random
intercepts and slopes used for prediction, a Poisson model with a random
effect per subject, and a binary model with an AR(1) process per
subject. The reeds, reading and ohio data come from the book’s R
package, brinla, whose licence does not allow them to be redistributed
here: `../data.R` downloads them from the book’s repository. The
nitrofen data come from the boot package. `../data.R` makes the data
frames used here and writes them to the CSV files that the Julia
vignette reads (see the [README](../README.md)).

``` r
source("../../common.R")
source("../data.R", chdir = TRUE)    # the data frames reeds, reading, nitrofen and ohio
```

## A single random effect: nitrogen in reeds

Five reeds were sampled at each of three sites and their nitrogen
content (%) measured. The sites are a random sample of possible sites,
so the model has a random effect per site:

$$y_{ij} = \mu + u_i + \epsilon_{ij}, \qquad u_i \sim N(0, \sigma_u^2), \qquad
\epsilon_{ij} \sim N(0, \sigma^2).$$

With only three sites $\sigma_u$ is poorly determined, and its prior
matters. A penalised-complexity (PC) prior for the precision
$\tau_u = \sigma_u^{-2}$ shrinks towards no site effect and puts
$P(\sigma_u > U) = 0.01$; as in the book, $U$ is three times the
standard deviation of the data:

``` r
U <- 3 * sd(reeds$nitrogen)
pc <- list(prec = list(prior = "pc.prec", param = c(U, 0.01)))
fit_reeds <- inla(nitrogen ~ 1 + f(site, model = "iid", hyper = pc), data = reeds,
                  control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
summary(fit_reeds)
```

    Time used:
        Pre = 3.78, Running = 0.868, Post = 0.0441, Total = 4.69 
    Fixed effects:
                 mean    sd 0.025quant 0.5quant 0.975quant  mode kld
    (Intercept) 3.029 0.286      2.448    3.029       3.61 3.029   0

    Random effects:
      Name    Model
        site IID model

    Model hyperparameters:
                                             mean   sd 0.025quant 0.5quant
    Precision for the Gaussian observations 13.85 5.32       5.93    13.02
    Precision for site                       8.33 8.55       0.96     5.80
                                            0.975quant  mode
    Precision for the Gaussian observations      26.53 11.48
    Precision for site                           30.90  2.60

    Deviance Information Criterion (DIC) ...............: 10.61
    Deviance Information Criterion (DIC, saturated) ....: 21.28
    Effective number of parameters .....................: 3.95

    Watanabe-Akaike information criterion (WAIC) ...: 10.84
    Effective number of parameters .................: 3.56

    Marginal log-Likelihood:  -14.86 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

The posteriors of the standard deviations, from those of the precisions:

``` r
sd_marginal <- function(m) inla.tmarginal(function(tau) 1 / sqrt(tau), m)
sigmas <- lapply(fit_reeds$marginals.hyperpar, sd_marginal)
names(sigmas) <- c("error", "site")
t(sapply(sigmas, function(m) unlist(inla.zmarginal(m, silent = TRUE))))
```

               mean         sd quant0.025 quant0.25  quant0.5 quant0.75 quant0.975
    error 0.2834302 0.05475972  0.1945718 0.2441928 0.2766663 0.3156580  0.4088143
    site  0.4614465 0.21680909  0.1804759 0.3091682 0.4139140 0.5606786  1.0127998

``` r
plot(sigmas$error, type = "l", xlim = c(0, 1.5), xlab = "nitrogen (%)", ylab = "density")
lines(sigmas$site, lty = 2)
legend("topright", c("error", "site"), lty = 1:2)
```

<div id="fig-reeds">

![](10_brinla_glmm_files/figure-commonmark/fig-reeds-1.png)

Figure 1: Posteriors of the error and site standard deviations of the
reeds model.

</div>

## Longitudinal data: predicting a child’s reading score

The reading scores `piat` (Peabody Individual Achievement Test) of 89
children were recorded at ages 6.5, 8.5 and 10.5 (`agegrp`). The scores
of each child follow their own straight line in age, centred at 8.5
(`cagegrp`), so each child has a random intercept and a random slope,
which may be correlated:

$$\text{piat}_{ij} = \beta_0 + \beta_1 c_{ij} + a_i + b_i c_{ij} + \epsilon_{ij}, \qquad
(a_i, b_i) \sim N_2(0, \Sigma).$$

In R-INLA, correlated pairs are an `iid2d` effect of length $2n$, the
first $n$ values being the $a_i$ and the last $n$ the $b_i$. The slopes
enter the predictor through a `copy` of the second half, weighted by
$c_{ij}$. The prior of the precision matrix $\Sigma^{-1}$ is R-INLA’s
default Wishart prior.

A new child (90) scored 18 and 25 at ages 6.5 and 8.5; its score at 10.5
is unknown. Its rows are added to the data with a missing score at 10.5,
so the fitted value of that row is a prediction that uses the child’s
own scores:

``` r
reading <- rbind(reading, data.frame(id = 90, agegrp = c(6.5, 8.5, 10.5), piat = c(18, 25, NA),
                                     cagegrp = c(-2, 0, 2)))
nid <- max(reading$id)
reading$numid <- reading$id
reading$slopeid <- reading$id + nid
fit_reading <- inla(piat ~ cagegrp + f(numid, model = "iid2d", n = 2 * nid) + f(slopeid, cagegrp, copy = "numid"),
                    data = reading, control.predictor = list(compute = TRUE),
                    control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
fit_reading$summary.fixed
```

                     mean        sd 0.025quant 0.5quant 0.975quant     mode
    (Intercept) 31.168020 0.6943736  29.802889 31.16814  32.532445 31.16814
    cagegrp      5.023258 0.2912645   4.450794  5.02331   5.595428  5.02331
                         kld
    (Intercept) 1.010693e-08
    cagegrp     7.970271e-09

``` r
fit_reading$summary.hyperpar
```

                                                  mean          sd 0.025quant
    Precision for the Gaussian observations 0.03347802 0.003733969  0.0266834
    Precision for numid (component 1)       0.03167652 0.006310091  0.0211812
    Precision for numid (component 2)       0.28937773 0.081932979  0.1626636
    Rho1:2 for numid                        0.94394587 0.050968541  0.8045293
                                              0.5quant 0.975quant       mode
    Precision for the Gaussian observations 0.03328785 0.04136554 0.03294265
    Precision for numid (component 1)       0.03102837 0.04592435 0.02972009
    Precision for numid (component 2)       0.27795277 0.48251498 0.25610852
    Rho1:2 for numid                        0.95907955 0.99020429 0.97711514

The fitted values of the new child’s rows, the posteriors of its mean
score at each age:

``` r
prediction <- fit_reading$summary.fitted.values[reading$id == 90, ]
prediction
```

                             mean       sd 0.025quant 0.5quant 0.975quant     mode
    fitted.Predictor.268 19.75764 1.896052   15.84549 19.81826   23.35998 19.95634
    fitted.Predictor.269 27.64435 3.847442   20.07470 27.65072   35.17797 27.66385
    fitted.Predictor.270 35.53004 6.518786   22.67295 35.54689   48.29262 35.58195

``` r
plot(piat ~ agegrp, data = reading, type = "n", xlab = "age", ylab = "PIAT score")
for (i in 1:89) lines(piat ~ agegrp, data = reading[reading$id == i, ], col = "grey")
points(c(6.5, 8.5), c(18, 25), pch = 19)
lines(c(6.5, 8.5, 10.5), prediction$mean, lwd = 2)
lines(c(6.5, 8.5, 10.5), prediction$`0.025quant`, lty = 2)
lines(c(6.5, 8.5, 10.5), prediction$`0.975quant`, lty = 2)
```

<div id="fig-reading">

![](10_brinla_glmm_files/figure-commonmark/fig-reading-1.png)

Figure 2: Reading scores of the 89 children (grey), and the new child’s
scores (points) with the posterior mean and 95% interval of its line.

</div>

The book first fits random intercepts alone. With R-INLA’s default
log-gamma(1, 5e-5) prior for their precision, that model’s posterior has
a second, spurious mode near the mode of the prior (a precision of
$1/(5\times 10^{-5}) = 20\,000$, i.e. no random effect), and from its
default initial value R-INLA’s optimiser finds that mode rather than the
main one; a PC prior or another initial value avoids it.

## A Poisson GLMM: water fleas and nitrofen

Fifty water fleas (*Ceriodaphnia dubia*) were kept, ten each, at five
concentrations `conc` of the herbicide nitrofen, and their live
offspring `live` counted in each of three broods. The counts are
Poisson, with a log rate that depends on the scaled concentration
`sconc` (`conc`/300), the brood and their interaction, and a random
effect per flea for the variation between fleas:

$$\text{live}_{ij} \sim \text{Poisson}(\lambda_{ij}), \qquad
\log\lambda_{ij} = \beta_j + \gamma_j\,\text{sconc}_i + u_i, \qquad u_i \sim N(0, \sigma_u^2),$$

for flea $i$ and brood $j$, here with R-INLA’s default priors.

``` r
nitrofen$brood <- factor(nitrofen$brood)
fit_nitrofen <- inla(live ~ sconc * brood + f(id, model = "iid"), family = "poisson", data = nitrofen,
                     control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE), control.inla = list(cmin = 0))
fit_nitrofen$summary.fixed
```

                        mean        sd 0.025quant    0.5quant 0.975quant
    (Intercept)   1.63596551 0.1364180  1.3674492  1.63616846  1.9033383
    sconc        -0.04215731 0.2186097 -0.4744736 -0.04115322  0.3843907
    brood2        1.16796974 0.1376614  0.8985200  1.16779586  1.4384076
    brood3        1.35050798 0.1350593  1.0861972  1.35032167  1.6158776
    sconc:brood2 -1.66845762 0.2485082 -2.1574148 -1.66787617 -1.1828012
    sconc:brood3 -1.82602487 0.2449938 -2.3082155 -1.82539707 -1.3473988
                        mode          kld
    (Intercept)   1.63617141 6.154534e-09
    sconc        -0.04117165 1.110990e-08
    brood2        1.16779447 4.535452e-10
    brood3        1.35032019 5.352392e-10
    sconc:brood2 -1.66787058 1.437171e-09
    sconc:brood3 -1.82539116 1.727579e-09

``` r
fit_nitrofen$summary.hyperpar
```

                         mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for id 13.17623 6.043194   5.785169 11.85388    28.1897 9.995884

The rate falls with the concentration in the second and third broods but
not in the first. The conditional predictive ordinates (CPO) flag the
observations that the model predicts worst from the others:

``` r
plot(log(fit_nitrofen$cpo$cpo), xlab = "observation", ylab = "log CPO")
nitrofen[which.min(fit_nitrofen$cpo$cpo), ]
```

        id conc brood live    sconc
    134 45  310     2   10 1.033333

<div id="fig-nitrofen">

![](10_brinla_glmm_files/figure-commonmark/fig-nitrofen-1.png)

Figure 3: Log CPO of the observations of the nitrofen model.

</div>

## A binary GLMM with AR(1) effects: wheezing children

The Ohio data record whether each of 537 children wheezed (`resp`) at
ages 7, 8, 9 and 10 (`age` -2 to 1), and whether their mother smoked in
the first year of the study (`smoke`). The log odds of wheezing depend
on age (as a factor) and smoking, plus a stationary AR(1) process over
each child’s four visits (`obst`). `replicate = repl` gives each child
an independent copy of the process, with shared hyperparameters:

``` r
ohio$agef <- factor(ohio$age)
fit_ohio <- inla(resp ~ agef + smoke + f(obst, model = "ar1", replicate = repl), family = "binomial", data = ohio,
                 control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
fit_ohio$summary.fixed
```

                       mean        sd  0.025quant    0.5quant 0.975quant
    (Intercept) -2.75922579 0.2208045 -3.21008865 -2.75383635 -2.3408080
    agef-1       0.08113717 0.1922503 -0.29577250  0.08109539  0.4582849
    agef0       -0.04543535 0.1956195 -0.42925473 -0.04537635  0.3380453
    agef1       -0.56479711 0.2097401 -0.97735158 -0.56438118 -0.1546274
    smoke        0.38724374 0.2420450 -0.08572812  0.38642210  0.8649020
                       mode          kld
    (Intercept) -2.75427257 1.426407e-07
    agef-1       0.08109529 1.374568e-11
    agef0       -0.04537699 2.487193e-11
    agef1       -0.56438490 1.051943e-09
    smoke        0.38642943 6.889170e-09

``` r
fit_ohio$summary.hyperpar
```

                            mean         sd 0.025quant  0.5quant 0.975quant
    Precision for obst 0.2630054 0.04583991  0.1846772 0.2589767  0.3645959
    Rho for obst       0.9849141 0.01527430  0.9440816 0.9896432  0.9988544
                            mode
    Precision for obst 0.2509131
    Rho for obst       0.9967938

The correlation between a child’s successive visits is close to 1, so
the AR(1) processes behave almost like random intercepts. The odds
ratios of the age groups and of maternal smoking:

``` r
exp(fit_ohio$summary.fixed[-1, c("0.025quant", "0.5quant", "0.975quant")])
```

           0.025quant  0.5quant 0.975quant
    agef-1  0.7439567 1.0844743  1.5813595
    agef0   0.6509941 0.9556378  1.4022040
    agef1   0.3763064 0.5687120  0.8567344
    smoke   0.9178437 1.4717058  2.3747733
