# Abundance and occupancy from repeated counts in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Detection](#detection)
  - [Abundance](#abundance)
  - [Abundance over the years](#abundance-over-the-years)
- [Detection against abundance](#detection-against-abundance)
- [Mallards](#mallards)
- [Site occupancy](#site-occupancy)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Counts of animals miss some of the animals that are there. If a site is
visited several times while its population stays the same, the counts of
the visits vary only through **detection**, and their variation tells
how many animals are missed. The **N-mixture model** (Royle 2004) makes
this precise: site $i$ holds $N_i$ animals, a Poisson or negative
binomial number with mean $\lambda_i$, and each of the $J$ visits counts
each animal independently with probability $p_i$,

$$N_i \sim \text{NegBin}(\lambda_i, \phi), \qquad
y_{ij} \mid N_i \sim \text{Binomial}(N_i, p_i), \quad j = 1, \dots, J,$$

with $\log \lambda_i = \mathbf{x}_i^\top \boldsymbol{\beta}$ and
$\text{logit}\, p_i = \mathbf{z}_i^\top \boldsymbol{\alpha}$. The
negative binomial has variance $\lambda_i(1 + \phi \lambda_i)$, and
$\phi = 0$ gives the Poisson.

When only detection or non-detection is recorded, the **site-occupancy
model** (MacKenzie et al. 2002) asks whether a species is present: site
$i$ is occupied ($z_i = 1$) with probability $\psi_i$, and a visit to an
occupied site detects the species with probability $p_{ij}$,

$$z_i \sim \text{Bernoulli}(\psi_i), \qquad
y_{ij} \mid z_i \sim \text{Bernoulli}(z_i\, p_{ij}).$$

R-INLA fits both models as likelihoods of a site’s repeated observations
(Meehan et al. 2020). Its linear predictor models one part, and the
coefficients of the other are hyperparameters of the likelihood, whose
covariates are given with the observations in `inla.mdata`:

| Family | Linear predictor | Hyperparameters | Response |
|:---|:---|:---|:---|
| `nmix`, `nmixnb` | detection, $\text{logit}\, p_i$ | abundance $\boldsymbol\beta$ (and $\phi$) | `inla.mdata(counts, 1, x1, ...)` |
| `occupancy` | occupancy, $\text{logit}\, \psi_i$ | detection coefficients | `inla.mdata(detections, X)` |

So in the N-mixture families the detection covariates are those of the
site, while in the occupancy family each visit has its own.

The vignette follows Meehan et al. (2020): counts simulated with their
design, and the counts of mallards of Kéry et al. (2005), distributed
with the R package unmarked (Fiske and Chandler 2011). The models are
fitted with integrated nested Laplace approximations (INLA, Rue et al.
2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and R
(R Core Team 2026), with figures drawn by ggplot2 (Wickham 2016). The
[Julia vignette](../26_nmixture_occupancy.qmd) fits the same models with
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
them, so the last digits of its results vary from run to run. TAUCS also
avoids the expired evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The simulated data follow the design of Meehan et al. (2020): 72 sites,
each counted three times in each of 9 years. The abundance $N$ of a site
in a year is negative binomial with mean
$\lambda = \exp(2 + 2 x_1 - 3 x_2 + x_3)$ and size 3 ($\phi = 1/3$), for
site covariates $x_1$ and $x_2$ and a year covariate $x_3$, and each
count is $\text{Binomial}(N, p)$ with
$\text{logit}\, p = 1 - 2 x_1 + x_4$, for a covariate $x_4$ of the site
and year, such as the weather. The covariate $x_1$ raises abundance but
lowers detection. The file `simulated.csv`, written by the vignettes’
`generate_data.jl`, also keeps the true abundances.

``` r
simulated <- read.csv("../simulated.csv")
head(simulated, 3)
```

      site year y1 y2 y3      x1      x2   x3      x4 N
    1    1    1  0  1  0  0.4404  0.3072 -0.5 -0.2754 1
    2    2    1  5  6  5  0.1170 -0.3398 -0.5  0.4012 7
    3    3    1  2  2  1 -0.3716 -0.1675 -0.5 -0.4901 3

``` r
counts <- as.matrix(simulated[, c("y1", "y2", "y3")])
c(site_years = nrow(simulated), mean_N = mean(simulated$N), mean_count = mean(counts),
  mean_largest_count = mean(apply(counts, 1, max)))
```

            site_years             mean_N         mean_count mean_largest_count 
            648.000000          10.973765           7.578189           8.578704 

The counts see about two thirds of the animals, and even the largest of
three counts misses some.

The mallard data are distributed with unmarked under the GNU General
Public License, so they are not part of this repository: this vignette
reads them from unmarked’s repository, at a fixed commit, and writes the
CSV file that the Julia vignette reads (render this vignette first),
with doubles to 17 significant digits. Four of the 239 quadrats were
never surveyed, and we keep the other 235.

``` r
unmarked <- "https://raw.githubusercontent.com/cran/unmarked/fc0c7119d86c53c9e48a4db10ff2170819cd245f"
load(url(paste0(unmarked, "/data/mallard.RData")))
mallard <- data.frame(y1 = mallard.y[, 1], y2 = mallard.y[, 2], y3 = mallard.y[, 3], mallard.site,
                      ivel1 = mallard.obs$ivel[, 1], ivel2 = mallard.obs$ivel[, 2], ivel3 = mallard.obs$ivel[, 3],
                      date1 = mallard.obs$date[, 1], date2 = mallard.obs$date[, 2], date3 = mallard.obs$date[, 3])
mallard <- mallard[rowSums(!is.na(mallard.y)) > 0, ]
mallard$ivel <- rowMeans(mallard[, c("ivel1", "ivel2", "ivel3")], na.rm = TRUE)
mallard$date <- rowMeans(mallard[, c("date1", "date2", "date3")], na.rm = TRUE)
write_csv17 <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) ifelse(is.na(v), "", sprintf("%.17g", v)) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE, na = "")
}
write_csv17(mallard, "../mallard.csv")
head(mallard[, 1:6], 3)
```

      y1 y2 y3   elev length forest
    1  0  0  0 -1.173  0.801 -1.156
    2  0  0  0 -1.127  0.115 -0.501
    3  3  2  1 -0.198 -0.479 -0.101

The quadrats are 1-km² squares of Switzerland’s breeding bird survey,
each surveyed up to three times in a breeding season along a route (Kéry
et al. 2005). `length`, `elev` and `forest` are the route’s length and
the quadrat’s elevation and forest cover, and `ivel` and `date` the
effort (time per unit of route) and the date of each survey, all
standardised; `ivel` and `date` without a number are their means over
the surveys. Mallards are rare: most quadrats never record one.

``` r
c(quadrats = nrow(mallard), with_a_mallard = sum(rowSums(mallard[, 1:3] > 0, na.rm = TRUE) > 0),
  largest_count = max(mallard[, 1:3], na.rm = TRUE))
```

          quadrats with_a_mallard  largest_count 
               235             40             12 

## The model

For the simulated data, the abundance follows the simulation’s model,

$$\log \lambda_i = \beta_1 + \beta_2 x_{1i} + \beta_3 x_{2i} + \beta_4 x_{3i},
\qquad
\text{logit}\, p_i = \alpha_0 + \alpha_1 x_{1i} + \alpha_2 x_{4i} ,$$

with a negative binomial abundance (`nmixnb`). As Meehan et al. (2020),
we give all the coefficients vague $N(0, 100)$ priors and the log
overdispersion $\log \phi$ a flat prior; R-INLA’s default priors on the
abundance coefficients are $N(0, 1)$, too narrow here.

## Fitting the model

The response holds the three counts of each site and year, a 1 for the
intercept of $\log \lambda$, and the abundance covariates:

``` r
sim_data <- list(Y = inla.mdata(counts, 1, simulated$x1, simulated$x2, simulated$x3),
                 x1 = simulated$x1, x4 = simulated$x4)
vague <- list(prior = "normal", param = c(0, 0.01))
vague_fixed <- list(prec.intercept = 0.01, prec = 0.01)
nb_hyper <- list(beta1 = vague, beta2 = vague, beta3 = vague, beta4 = vague,
                 overdispersion = list(prior = "flat", param = numeric()))
fit_nb <- inla(Y ~ 1 + x1 + x4, data = sim_data, family = "nmixnb", control.fixed = vague_fixed,
               control.family = list(hyper = nb_hyper), control.compute = list(dic = TRUE, waic = TRUE))
summary(fit_nb)
```

    Time used:
        Pre = 1.16, Running = 11.7, Post = 0.101, Total = 13 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept)  1.033 0.057      0.920    1.033      1.143  1.033   0
    x1          -2.511 0.240     -2.985   -2.510     -2.045 -2.510   0
    x4           0.854 0.161      0.539    0.854      1.170  0.854   0

    Model hyperparameters:
                                             mean    sd 0.025quant 0.5quant
    beta[1] for NMixNB observations         2.007 0.034      1.940    2.007
    beta[2] for NMixNB observations         2.005 0.141      1.731    2.005
    beta[3] for NMixNB observations        -2.951 0.114     -3.175   -2.951
    beta[4] for NMixNB observations         1.006 0.088      0.835    1.005
    overdispersion for NMixNB observations  0.334 0.028      0.282    0.332
                                           0.975quant  mode
    beta[1] for NMixNB observations             2.073  2.01
    beta[2] for NMixNB observations             2.284  2.00
    beta[3] for NMixNB observations            -2.726 -2.95
    beta[4] for NMixNB observations             1.181  1.00
    overdispersion for NMixNB observations      0.391  0.33

    Deviance Information Criterion (DIC) ...............: 7828.35
    Deviance Information Criterion (DIC, saturated) ....: -4085.89
    Effective number of parameters .....................: 7.86

    Watanabe-Akaike information criterion (WAIC) ...: 7828.90
    Effective number of parameters .................: 8.29

    Marginal log-Likelihood:  -3940.59 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Detection

The fixed effects are the coefficients of the logit of the detection
probability, close to the values of the simulation:

``` r
cbind(fit_nb$summary.fixed[, 1:5], true = c(1, -2, 1))
```

                      mean         sd 0.025quant   0.5quant 0.975quant true
    (Intercept)  1.0328769 0.05692348  0.9198706  1.0333863   1.143123    1
    x1          -2.5112371 0.23965810 -2.9845435 -2.5099250  -2.045014   -2
    x4           0.8542378 0.16090947  0.5392929  0.8540228   1.170406    1

### Abundance

The hyperparameters `beta[1]` to `beta[4]` are the coefficients of
$\log \lambda$, and the overdispersion is $\phi$:

``` r
cbind(fit_nb$summary.hyperpar[, 1:5], true = c(2, 2, -3, 1, 1 / 3))
```

                                                 mean         sd 0.025quant
    beta[1] for NMixNB observations         2.0067041 0.03368256  1.9402038
    beta[2] for NMixNB observations         2.0053559 0.14061951  1.7307839
    beta[3] for NMixNB observations        -2.9506557 0.11414430 -3.1750451
    beta[4] for NMixNB observations         1.0060156 0.08774332  0.8352130
    overdispersion for NMixNB observations  0.3335663 0.02762170  0.2823262
                                             0.5quant 0.975quant       true
    beta[1] for NMixNB observations         2.0067695   2.072824  2.0000000
    beta[2] for NMixNB observations         2.0045832   2.284451  2.0000000
    beta[3] for NMixNB observations        -2.9507674  -2.725618 -3.0000000
    beta[4] for NMixNB observations         1.0053572   1.180687  1.0000000
    overdispersion for NMixNB observations  0.3324886   0.391003  0.3333333

### Abundance over the years

The mean abundance of a site in year $t$ is the average of $\lambda_i$
over the sites. Samples from the posterior of the hyperparameters give
its posterior (<a href="#fig-years" class="quarto-xref">Figure 1</a>),
which we set beside the true mean abundance and the mean of the largest
of the three counts, a common index of abundance that ignores detection:

``` r
set.seed(26)
beta <- inla.hyperpar.sample(1000, fit_nb)[, 1:4]
sites <- simulated[simulated$year == 1, c("x1", "x2")]
years <- unique(simulated[, c("year", "x3")])
lambda <- sapply(years$x3, function(x3) {
    rowMeans(exp(beta[, 1] + outer(beta[, 2], sites$x1) + outer(beta[, 3], sites$x2) + beta[, 4] * x3))
})
by_year <- data.frame(year = years$year, mean = colMeans(lambda),
                      lower = apply(lambda, 2, quantile, 0.025), upper = apply(lambda, 2, quantile, 0.975),
                      true = tapply(simulated$N, simulated$year, mean),
                      largest_count = tapply(apply(counts, 1, max), simulated$year, mean))
ggplot(by_year, aes(year)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), fill = "grey80") +
    geom_line(aes(y = mean)) +
    geom_point(aes(y = true)) +
    geom_point(aes(y = largest_count), shape = 2) +
    scale_x_continuous(breaks = years$year) +
    labs(x = "year", y = "mean abundance of a site") +
    theme_minimal()
```

<div id="fig-years">

![](26_nmixture_occupancy_files/figure-commonmark/fig-years-1.svg)

Figure 1: Mean abundance of a site in each year: posterior mean and 95%
interval (line and band), the true mean of the simulated abundances
(points) and the mean of the largest count (triangles).

</div>

The model recovers the trend and the level of abundance, while the
largest count falls short of it in every year.

## Detection against abundance

The expected count is $\lambda_i p_i$, so a regression of the counts
alone estimates the sum of a covariate’s effects on $\log \lambda$ and
on $\log p$. A negative binomial regression of all the counts on the
four covariates:

``` r
long <- data.frame(y = c(counts), x1 = simulated$x1, x2 = simulated$x2, x3 = simulated$x3, x4 = simulated$x4)
fit_glm <- inla(y ~ x1 + x2 + x3 + x4, family = "nbinomial", data = long)
fit_glm$summary.fixed[, 1:5]
```

                      mean         sd 0.025quant   0.5quant 0.975quant
    (Intercept)  1.6646170 0.01753040  1.6302265  1.6646212   1.698983
    x1           1.3478849 0.07335638  1.2040911  1.3478615   1.491812
    x2          -2.9676253 0.06863338 -3.1023472 -2.9675814  -2.833153
    x3           0.9929341 0.05240979  0.8902001  0.9929169   1.095766
    x4           0.2605277 0.05720363  0.1483243  0.2605343   0.372693

Its coefficient of $x_1$ is the net effect of more animals that are
harder to see, smaller than either. The N-mixture model separates the
two through the binomial variation of the repeated counts of the same
animals (Royle 2004): an abundance coefficient near 2 and a detection
coefficient near $-2$. This rests on its assumptions, a closed
population between the visits and independent detections, and on the
form of the abundance distribution (Meehan et al. 2020). With a Poisson
abundance (`nmix`), the model cannot absorb the extra variation of the
abundances, its abundance coefficients are biased, and DIC and WAIC
strongly prefer the negative binomial:

``` r
fit_poisson <- inla(Y ~ 1 + x1 + x4, data = sim_data, family = "nmix", control.fixed = vague_fixed,
                    control.family = list(hyper = nb_hyper[1:4]), control.compute = list(dic = TRUE, waic = TRUE))
fit_poisson$summary.hyperpar[, 1:5]
```

                                        mean         sd 0.025quant   0.5quant
    beta[1] for NMix observations  1.9334683 0.01915436  1.8957914  1.9334573
    beta[2] for NMix observations  1.7104688 0.07113239  1.5698132  1.7106811
    beta[3] for NMix observations -2.8290239 0.06002568 -2.9468998 -2.8291255
    beta[4] for NMix observations  0.9405538 0.04152073  0.8586354  0.9406148
                                  0.975quant
    beta[1] for NMix observations   1.971209
    beta[2] for NMix observations   1.849887
    beta[3] for NMix observations  -2.710557
    beta[4] for NMix observations   1.022118

``` r
rbind(Poisson = c(DIC = fit_poisson$dic$dic, WAIC = fit_poisson$waic$waic),
      "negative binomial" = c(DIC = fit_nb$dic$dic, WAIC = fit_nb$waic$waic))
```

                           DIC     WAIC
    Poisson           8822.855 8830.435
    negative binomial 7828.346 7828.900

## Mallards

For the mallards, as Meehan et al. (2020), the abundance depends on the
route’s length and the quadrat’s elevation and forest cover, and the
detection on the quadrat’s mean survey effort and date, with a quadratic
term in the date:

``` r
mallard_counts <- as.matrix(mallard[, c("y1", "y2", "y3")])
mallard_data <- list(Y = inla.mdata(mallard_counts, 1, mallard$length, mallard$elev, mallard$forest),
                     ivel = mallard$ivel, date = mallard$date, date2 = mallard$date^2)
fit_mallard <- inla(Y ~ 1 + ivel + date + date2, data = mallard_data, family = "nmixnb",
                    control.fixed = vague_fixed, control.family = list(hyper = nb_hyper))
summary(fit_mallard)
```

    Time used:
        Pre = 0.656, Running = 6.57, Post = 0.0415, Total = 7.27 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -0.522 0.407     -1.351   -0.510      0.245 -0.508   0
    ivel         0.004 0.228     -0.452    0.007      0.444  0.008   0
    date        -0.966 0.541     -1.967   -0.993      0.193 -1.073   0
    date2       -0.313 0.360     -0.984   -0.327      0.453 -0.324   0

    Model hyperparameters:
                                             mean    sd 0.025quant 0.5quant
    beta[1] for NMixNB observations        -1.375 0.373     -2.109   -1.375
    beta[2] for NMixNB observations        -0.225 0.233     -0.686   -0.224
    beta[3] for NMixNB observations        -0.991 0.408     -1.794   -0.990
    beta[4] for NMixNB observations        -0.779 0.234     -1.243   -0.778
    overdispersion for NMixNB observations  2.333 0.854      1.068    2.197
                                           0.975quant   mode
    beta[1] for NMixNB observations            -0.642 -1.375
    beta[2] for NMixNB observations             0.232 -0.221
    beta[3] for NMixNB observations            -0.189 -0.989
    beta[4] for NMixNB observations            -0.322 -0.772
    overdispersion for NMixNB observations      4.383  1.947

    Marginal log-Likelihood:  -262.58 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

Mallards are fewer at higher elevations (`beta[3]`) and in more forested
quadrats (`beta[4]`), while the route’s length (`beta[2]`) has no clear
effect. At average covariates, a quadrat holds about
$e^{-1.4} \approx 0.25$ mallards, and a survey detects each with a
probability of about $\text{logit}^{-1}(-0.5) \approx 0.4$, which tends
to fall as the season advances. The large overdispersion says that the
mallards are concentrated in a few quadrats.

## Site occupancy

Recording only whether a survey saw a mallard turns the counts into
detection histories. In the occupancy family, the linear predictor is
the logit of the probability $\psi_i$ that a quadrat is occupied, here a
function of its elevation, forest cover and route length, and the
detection probability of each survey has its own covariates: an
intercept, the date and the effort, three columns per survey in the
matrix `X`. A survey that did not take place has no detection, and its
covariates, set to 0, are not used.

``` r
detections <- 1 * (mallard_counts > 0)
X <- cbind(1, mallard$date1, mallard$ivel1, 1, mallard$date2, mallard$ivel2, 1, mallard$date3, mallard$ivel3)
X[is.na(X)] <- 0
occupancy_data <- list(Y = inla.mdata(detections, X), elev = mallard$elev, forest = mallard$forest,
                       length = mallard$length)
fit_occupancy <- inla(Y ~ 1 + elev + forest + length, data = occupancy_data, family = "occupancy",
                      control.fixed = vague_fixed,
                      control.family = list(hyper = list(beta1 = vague, beta2 = vague, beta3 = vague)),
                      control.predictor = list(compute = TRUE, link = 1))
summary(fit_occupancy)
```

    Time used:
        Pre = 0.646, Running = 0.778, Post = 0.0267, Total = 1.45 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -2.173 0.286     -2.733   -2.173     -1.610 -2.173   0
    elev        -1.362 0.310     -1.968   -1.362     -0.752 -1.362   0
    forest      -0.796 0.243     -1.274   -0.796     -0.319 -0.796   0
    length       0.096 0.249     -0.392    0.096      0.584  0.096   0

    Model hyperparameters:
                                         mean    sd 0.025quant 0.5quant 0.975quant
    beta[0] for occupancy observations  0.565 0.247      0.084    0.564       1.05
    beta[1] for occupancy observations -0.257 0.152     -0.560   -0.256       0.04
    beta[2] for occupancy observations -0.013 0.253     -0.508   -0.015       0.49
                                         mode
    beta[0] for occupancy observations  0.557
    beta[1] for occupancy observations -0.253
    beta[2] for occupancy observations -0.021

    Marginal log-Likelihood:  -178.68 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

A quadrat with average elevation, forest cover and route length is
occupied with probability about $\text{logit}^{-1}(-2.2) \approx 0.10$,
and occupancy falls with elevation and forest cover
(<a href="#fig-occupancy" class="quarto-xref">Figure 2</a>). A survey on
an average date and with average effort detects mallards in an occupied
quadrat with probability about $\text{logit}^{-1}(0.56) \approx 0.64$,
so three surveys miss them with probability $(1 - 0.64)^3 \approx 0.05$.
Detection is therefore nearly certain, and the estimated proportion of
occupied quadrats is only a little above the proportion with a
detection:

``` r
mallard$occupancy <- fit_occupancy$summary.fitted.values$mean
c(with_a_detection = mean(rowSums(detections, na.rm = TRUE) > 0), occupied = mean(mallard$occupancy))
```

    with_a_detection         occupied 
           0.1702128        0.1801287 

``` r
ggplot(mallard, aes(elev, occupancy, colour = forest)) +
    geom_point() +
    scale_colour_viridis_c() +
    labs(x = "elevation (standardised)", y = "probability of occupancy", colour = "forest") +
    theme_minimal()
```

<div id="fig-occupancy">

![](26_nmixture_occupancy_files/figure-commonmark/fig-occupancy-1.svg)

Figure 2: Posterior mean probability that a quadrat is occupied by
mallards, against its standardised elevation, coloured by its
standardised forest cover.

</div>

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
official_fits <- list(nmixnb = fit_nb, glm = fit_glm, nmix = fit_poisson, mallard = fit_mallard,
                      occupancy = fit_occupancy)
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
forked <- with_rinla_fork(function(sim_data, long, mallard_data, occupancy_data) {
    vague <- list(prior = "normal", param = c(0, 0.01))
    vague_fixed <- list(prec.intercept = 0.01, prec = 0.01)
    nb_hyper <- list(beta1 = vague, beta2 = vague, beta3 = vague, beta4 = vague,
                     overdispersion = list(prior = "flat", param = numeric()))
    criteria <- list(dic = TRUE, waic = TRUE)
    fits <- list(
        nmixnb = inla(Y ~ 1 + x1 + x4, data = sim_data, family = "nmixnb", control.fixed = vague_fixed,
                      control.family = list(hyper = nb_hyper), control.compute = criteria),
        glm = inla(y ~ x1 + x2 + x3 + x4, family = "nbinomial", data = long),
        nmix = inla(Y ~ 1 + x1 + x4, data = sim_data, family = "nmix", control.fixed = vague_fixed,
                    control.family = list(hyper = nb_hyper[1:4]), control.compute = criteria),
        mallard = inla(Y ~ 1 + ivel + date + date2, data = mallard_data, family = "nmixnb",
                       control.fixed = vague_fixed, control.family = list(hyper = nb_hyper)),
        occupancy = inla(Y ~ 1 + elev + forest + length, data = occupancy_data, family = "occupancy",
                         control.fixed = vague_fixed,
                         control.family = list(hyper = list(beta1 = vague, beta2 = vague, beta3 = vague)),
                         control.predictor = list(compute = TRUE, link = 1)))
    list(fits = fits, build = rinla_build())
}, sim_data = sim_data, long = long, mallard_data = mallard_data, occupancy_data = occupancy_data)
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
    if (is.null(b) || nrow(b) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(t(ifelse(is.na(differences), "—", ifelse(differences == 0, "0", sprintf("%.1e", differences)))),
             align = "r")
```

|           | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:----------|------------------------:|-------------------:|---------------------:|
| nmixnb    |                -6.8e-02 |            2.3e-02 |              6.5e-03 |
| glm       |                 2.0e-07 |            2.0e-08 |              1.5e-08 |
| nmix      |                -1.1e-01 |            3.8e-02 |              1.6e-02 |
| mallard   |                -2.9e-01 |            7.8e-02 |              2.3e-02 |
| occupancy |                 1.7e-07 |            3.7e-06 |              5.0e-06 |

The N-mixture models differ by up to 8e-2 posterior standard deviations,
and their log marginal likelihoods by up to 0.3. Refits with the
official program plus one fix show that two related fixes explain them.
With R-INLA’s default `cmin = -Inf`, no bound on the curvature of the
likelihood, the official build for macOS takes the adaptive steps of the
likelihood’s finite differences that other builds take only for
`cmin = Inf` ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)).
That fix alone accounts for the differences of the simulated negative
binomial model. Without the bound, however, the Newton iterations of the
Poisson model and of the mallards’ model reach points where the
precision matrix is not positive definite, and R-INLA aborts ([R-INLA
bug
125](https://github.com/ecorecipes/r-inla/tree/fix/125-unbounded-curvature-newton-abort)):
the official program with fix 054 alone fails on the mallards, and
recovers from the Poisson model’s failure only by restarting from other
initial values. The forked build carries both fixes. The other
differences are tiny: the fixes of the skewness correction of the
hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
and of the units of the variational Bayes correction of the means (van
Niekerk and Rue 2024) ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
account for those of the regression of the counts and of the occupancy
model. The forked build’s latest fixes, of the step of the likelihoods’
curvatures ([R-INLA bug
136](https://github.com/ecorecipes/r-inla/tree/fix/136-likelihood-derivative-step-rounding-noise))
and of the variational Bayes correction’s Newton steps’ matrix ([R-INLA
bug
137](https://github.com/ecorecipes/r-inla/tree/fix/137-vb-mean-correction-hessian-never-updated)),
move its fits by up to 2e-3 posterior standard deviations, in the fixed
effects of the mallards’ model, and its log marginal likelihoods by up
to 2.4e-5.

## Summary

In this vignette we:

1.  Simulated repeated counts of populations with imperfect detection,
    and a covariate that raises abundance but lowers detection.
2.  Fitted a negative binomial N-mixture model, with the counts and the
    abundance covariates in `inla.mdata`, the detection model in the
    linear predictor and the abundance coefficients as hyperparameters,
    and recovered the simulation’s values and the trend in abundance.
3.  Saw that a regression of the counts estimates only the net effect of
    a covariate on abundance and detection, and that a Poisson abundance
    fits worse and biases the estimates.
4.  Estimated the abundance and detection of mallards in Switzerland.
5.  Fitted a site-occupancy model to the mallards’ detection histories,
    with detection covariates for each survey.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-fiske2011unmarked" class="csl-entry">

Fiske, Ian, and Richard Chandler. 2011. “Unmarked : An R Package for
Fitting Hierarchical Models of Wildlife Occurrence and Abundance.”
*Journal of Statistical Software* 43 (10): 1–23.
<https://doi.org/10.18637/jss.v043.i10>.

</div>

<div id="ref-kery2005modeling" class="csl-entry">

Kéry, Marc, J. Andrew Royle, and Hans Schmid. 2005. “Modeling Avian
Abundance from Replicated Counts Using Binomial Mixture Models.”
*Ecological Applications* 15 (4): 1450–61.
<https://doi.org/10.1890/04-1120>.

</div>

<div id="ref-mackenzie2002estimating" class="csl-entry">

MacKenzie, Darryl I., James D. Nichols, Gideon B. Lachman, Sam Droege,
J. Andrew Royle, and Catherine A. Langtimm. 2002. “Estimating Site
Occupancy Rates When Detection Probabilities Are Less Than One.”
*Ecology* 83 (8): 2248–55.
[https://doi.org/10.1890/0012-9658(2002)083\[2248:ESORWD\]2.0.CO;2](https://doi.org/10.1890/0012-9658(2002)083[2248:ESORWD]2.0.CO;2).

</div>

<div id="ref-meehan2020estimating" class="csl-entry">

Meehan, Timothy D., Nicole L. Michel, and Håvard Rue. 2020. “Estimating
Animal Abundance with N-Mixture Models Using the R-INLA Package for R.”
*Journal of Statistical Software* 95 (2): 1–26.
<https://doi.org/10.18637/jss.v095.i02>.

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

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-royle2004nmixture" class="csl-entry">

Royle, J. Andrew. 2004. “N-Mixture Models for Estimating Population Size
from Spatially Replicated Counts.” *Biometrics* 60 (1): 108–15.
<https://doi.org/10.1111/j.0006-341X.2004.00142.x>.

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
