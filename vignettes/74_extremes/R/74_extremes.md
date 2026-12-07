# Block maxima and threshold exceedances in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The GEV in quantiles](#the-gev-in-quantiles)
  - [The blended GEV](#the-blended-gev)
  - [Regression on quantiles, and
    priors](#regression-on-quantiles-and-priors)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects and
    hyperparameters](#fixed-effects-and-hyperparameters)
  - [The spread’s covariate](#the-spreads-covariate)
- [Annual maxima of the River
  Calder](#annual-maxima-of-the-river-calder)
- [Return levels](#return-levels)
- [Threshold exceedances](#threshold-exceedances)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Extreme value theory describes the largest values of a process, such as
the highest flow of a river in a year, which matter most for risk but
are by definition rare (Coles 2001). Two approximations make it
practical. The maximum of many independent values, such as the 365 daily
flows of a year, has approximately a **generalised extreme value** (GEV)
distribution,

$$P(Y \le y) = \exp\left\{-\left[1 + \xi \frac{y - \mu}{\sigma}\right]_+^{-1/\xi}\right\},$$

with location $\mu$, scale $\sigma > 0$ and **tail** (or shape)
parameter $\xi$: the tail is heavy for $\xi > 0$, as for the Fréchet
distribution, exponentially light for $\xi = 0$ (the Gumbel
distribution) and bounded for $\xi < 0$ (Coles 2001, ch. 3). And the
excess $Y - u$ of a value over a high threshold $u$ has approximately a
**generalised Pareto** (GP) distribution, with the same tail parameter,

$$P(Y - u \le y \mid Y > u) = 1 - \left(1 + \xi \frac{y}{\sigma_u}\right)_+^{-1/\xi}, \quad y > 0$$

(Coles 2001, ch. 4). Regression models for extremes let these
distributions change with covariates, as in a generalised linear model
(Davison and Smith 1990).

R-INLA fits both, with the linear predictor linked to a quantile of the
distribution rather than to its location or mean (Opitz et al. 2018;
Castro-Camilo et al. 2022):

| Data | Distribution | R-INLA | Linear predictor |
|:---|:---|:---|:---|
| block maxima | blended GEV | `family = "bgev"` | a quantile, by default the median |
| threshold exceedances | generalised Pareto | `family = "gp"` | the log of a quantile |

The vignette follows Castro-Camilo’s tutorial on the blended GEV
(Castro-Camilo 2024), Faraway’s analysis of the annual maximum flows of
the River Calder (Faraway 2020; Wang et al. 2018) and the section on
extremes of Krainski et al. (2019, sec. 6.2). Faraway and Krainski et
al. fitted R-INLA’s original `gev` family, which R-INLA has since
disabled in favour of the blended GEV (`bgev`), for reasons given below.
The flows come from the UK National River Flow Archive (National River
Flow Archive 2026), by way of brinla (Faraway et al. 2023). The models
are fitted with integrated nested Laplace approximations (INLA, Rue et
al. 2009) in R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023), in
R (R Core Team 2026), with figures drawn by ggplot2 (Wickham 2016). The
[Julia vignette](../74_extremes.qmd) fits the same models with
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

The vignette has three datasets. The first, written by the vignettes’
`generate_data.jl`, has 1,000 block maxima simulated from a GEV as in
Castro-Camilo’s tutorial: their median is $1 + 0.4 x_1$, their spread
(defined below) $0.3 e^{0.2 x_2}$ and their tail parameter $\xi = 0.1$,
with covariates $x_1 \sim N(0, 0.5^2)$ and $x_2 \sim N(0, 1)$.

``` r
maxima <- read.csv("../maxima.csv")
head(maxima, 3)
```

           x1     x2        y
    1 -0.1696 0.9864 0.957571
    2 -0.1007 0.1997 0.790634
    3 -0.0802 0.5829 0.912995

The second has the annual maximum flows of the River Calder at Calder
Hall, Cumbria (station 74006 of the National River Flow Archive), in the
41 water years from October 1973 to September 2014 (National River Flow
Archive 2026; Faraway 2020). They are distributed with brinla under the
GNU General Public License, so they are not part of this repository:
this vignette reads them from brinla’s repository, at a fixed commit,
and writes the CSV file that the Julia vignette reads (render this
vignette first).

``` r
brinla <- "https://raw.githubusercontent.com/julianfaraway/brinla/80c4ea33c4319f194d9212e8b9dfde34396be662"
con <- url(paste0(brinla, "/data/calder.rda"), "rb")
load(rawConnection(memDecompress(readBin(con, "raw", 1e6), type = "bzip2")))
close(con)
write.csv(calder, "../calder.csv", row.names = FALSE)
head(calder, 3)
```

            Date WaterYear   Flow
    1 1974-09-07      1973 40.293
    2 1975-04-21      1974 59.542
    3 1975-10-02      1975 36.127

`Date` is the day of the year’s largest flow, `Flow` that flow, in cubic
metres per second, and `WaterYear` the water year, which runs from
October to September and is numbered here by the year in which it
starts. The largest flow, 173 m$^3$/s, came on 3 August 1998, in the
water year 1997
(<a href="#fig-calder" class="quarto-xref">Figure 1</a>).

``` r
ggplot(calder, aes(WaterYear, Flow)) +
    geom_line(colour = "grey60") +
    geom_point() +
    labs(x = "water year", y = expression("maximum flow" ~ (m^3/s))) +
    theme_minimal()
```

<div id="fig-calder">

![](74_extremes_files/figure-commonmark/fig-calder-1.svg)

Figure 1: Annual maximum flows of the River Calder at Calder Hall.

</div>

The third, also from `generate_data.jl`, has 1,000 threshold exceedances
simulated from a GP as in Krainski et al. (2019, sec. 6.2.2), without
their spatial field: their median is $\exp(1 + 2x)$, with
$x \sim N(0, 1)$, and their tail parameter $\xi = 0.3$.

``` r
exceedances <- read.csv("../exceedances.csv")
summary(exceedances)
```

           x                  y            
     Min.   :-3.43160   Min.   :1.040e-03  
     1st Qu.:-0.64400   1st Qu.:4.939e-01  
     Median :-0.00080   Median :2.422e+00  
     Mean   : 0.01992   Mean   :2.841e+01  
     3rd Qu.: 0.67702   3rd Qu.:1.246e+01  
     Max.   : 3.20860   Max.   :2.402e+03  

## The model

### The GEV in quantiles

The GEV’s location and scale are not its mean and standard deviation,
which do not exist when $\xi \ge 1$ and $\xi \ge 1/2$, and they are hard
to give priors or covariates. R-INLA parameterises the GEV by a
quantile, the **location** $q_\alpha$ ($\alpha = 0.5$, the median, by
default), and by the **spread**
$s_\beta = q_{1 - \beta/2} - q_{\beta/2}$, the width of its central
$1 - \beta$ interval ($\beta = 0.25$ by default) (Castro-Camilo et al.
2022). Since the GEV’s quantiles are
$q_p = \mu + \sigma (\ell_p^{-\xi} - 1)/\xi$, with $\ell_p = -\log p$,

$$\sigma = \frac{\xi \, s_\beta}{\ell_{1 - \beta/2}^{-\xi} - \ell_{\beta/2}^{-\xi}},
\qquad
\mu = q_\alpha - \sigma \frac{\ell_\alpha^{-\xi} - 1}{\xi}.$$

``` r
gev_parameters <- function(q, spread, xi, alpha = 0.5, beta = 0.25) {
    l <- function(p) -log(p)
    sigma <- xi * spread / (l(1 - beta / 2)^-xi - l(beta / 2)^-xi)
    list(mu = q - sigma * (l(alpha)^-xi - 1) / xi, sigma = sigma, xi = xi)
}
gev_quantile <- function(p, par) par$mu + par$sigma * ((-log(p))^-par$xi - 1) / par$xi
```

### The blended GEV

For $\xi > 0$ the GEV has a lower bound, $\mu - \sigma/\xi$, which moves
with the parameters: an observation below it has probability zero, and
the likelihood changes abruptly near it, which troubles the Laplace
approximations and the search for the mode. The **blended GEV** of
Castro-Camilo et al. (2022) keeps the GEV’s distribution function $F$
above its quantile $b = q_{p_b}$ and replaces its lower tail by a Gumbel
distribution function $G$, whose support is the whole line, matched to
$F$ at its quantiles $a = q_{p_a}$ and $b$:

$$H(y) = F(y)^{p(y)} \, G(y)^{1 - p(y)},$$

where $p(y)$ rises from 0 at $a$ to 1 at $b$, as the distribution
function of a Beta(5, 5) distribution at $(y - a)/(b - a)$. R-INLA takes
$(p_a, p_b) = (0.1, 0.2)$ by default (`control.bgev`). Above $b$ the
blended GEV is the GEV, so its upper tail, which matters for extremes,
is the GEV’s. It needs $\xi \ge 0$, and R-INLA takes $\xi$ in $[0, 0.5)$
by default, so that the variance exists. Its density follows by
differentiating $\log H$:

``` r
dbgev <- function(y, q, spread, xi, p_mix = c(0.1, 0.2)) {
    par <- gev_parameters(q, spread, xi)
    a <- gev_quantile(p_mix[1], par)
    b <- gev_quantile(p_mix[2], par)
    scale_g <- (b - a) / (log(-log(p_mix[1])) - log(-log(p_mix[2])))
    loc_g <- a + scale_g * log(-log(p_mix[1]))
    t_f <- pmax(1 + xi * (y - par$mu) / par$sigma, 0)
    t_g <- exp(-(y - loc_g) / scale_g)
    u <- pmin(pmax((y - a) / (b - a), 0), 1)
    p <- pbeta(u, 5, 5)
    ## log F and its derivative, set to 0 below a, where F has no weight
    log_f <- ifelse(p > 0, -t_f^(-1 / xi), 0)
    dlog_f <- ifelse(p > 0, t_f^(-1 / xi - 1) / par$sigma, 0)
    log_h <- p * log_f - (1 - p) * t_g
    exp(log_h) * (dbeta(u, 5, 5) / (b - a) * (log_f + t_g) + p * dlog_f + (1 - p) * t_g / scale_g)
}
dgev <- function(y, q, spread, xi) {
    par <- gev_parameters(q, spread, xi)
    t <- pmax(1 + xi * (y - par$mu) / par$sigma, 0)
    ifelse(t > 0, t^(-1 / xi - 1) * exp(-t^(-1 / xi)) / par$sigma, 0)
}
```

<a href="#fig-bgev" class="quarto-xref">Figure 2</a> compares the two
densities for a median of 1, a spread of 0.3 and $\xi = 0.3$, on the log
scale. The GEV’s density falls to zero at its lower bound, 0.67, while
the blended GEV continues below the mixing interval $[a, b]$ as a Gumbel
density.

``` r
y <- seq(0.6, 1.6, length.out = 501)
mix <- gev_quantile(c(0.1, 0.2), gev_parameters(1, 0.3, 0.3))
densities <- rbind(data.frame(y = y, density = dgev(y, 1, 0.3, 0.3), distribution = "GEV"),
                   data.frame(y = y, density = dbgev(y, 1, 0.3, 0.3), distribution = "blended GEV"))
ggplot(subset(densities, density > 0), aes(y, log(density), colour = distribution, linetype = distribution)) +
    annotate("rect", xmin = mix[1], xmax = mix[2], ymin = -Inf, ymax = Inf, fill = "grey85") +
    geom_line() +
    coord_cartesian(ylim = c(-15, 2.5)) +
    labs(x = "y", y = "log density", colour = NULL, linetype = NULL) +
    theme_minimal()
```

<div id="fig-bgev">

![](74_extremes_files/figure-commonmark/fig-bgev-1.svg)

Figure 2: Log densities of the GEV and the blended GEV with median 1,
spread 0.3 and tail parameter 0.3. The grey band is the mixing interval,
between the GEV’s 0.1 and 0.2 quantiles.

</div>

### Regression on quantiles, and priors

For block maxima $y_i$ the model is

$$y_i \sim \text{bGEV}(q_{\alpha, i}, s_{\beta, i}, \xi), \qquad
q_{\alpha, i} = \eta_i = \beta_0 + \beta_1 x_{1i}, \qquad
\log s_{\beta, i} = \theta_1 + \gamma_1 x_{2i}:$$

the linear predictor gives the location, and the log spread, and the
tail parameter on its internal scale, can have linear models of their
own, whose coefficients are hyperparameters. For threshold exceedances,
the linear predictor gives the log of the $\alpha$-quantile of the GP,
$q_\alpha = e^{\eta}$, and its scale is
$\sigma = \xi q_\alpha / ((1 - \alpha)^{-\xi} - 1)$ (Opitz et al. 2018).

The priors are R-INLA’s defaults. The fixed effects have $N(0, 1000)$
priors. The spread $e^{\theta_1}$ has a Gamma(1, 3) prior, an
exponential distribution with mean 1/3: it suits data whose spread is of
order one, which is why the flows below are rescaled. The coefficients
$\gamma$ have $N(0, 1/300)$ priors, which keep them small. The tail
parameter has a **penalised complexity** (PC) prior (Simpson et al.
2017; Opitz et al. 2018), which shrinks it towards the base model
$\xi = 0$: the distance $d(\xi) = \xi \sqrt{2/(1 - \xi)}$ from the base
model has an exponential distribution with rate $\lambda = 7$,
restricted to $\xi$ in $[0, 0.5)$ (`pc.gevtail`).

## Fitting the model

A `bgev` response is an `inla.mdata` object: the observations, then the
matrix of the covariates of the log spread and that of the covariates of
the tail, even if they have no columns. Here the spread has one
covariate, $x_2$, and the tail none. A matrix with no columns cannot be
a column of a data frame, so the data are a list.

``` r
null <- matrix(nrow = nrow(maxima), ncol = 0)
maxima_data <- list(y = maxima$y, x1 = maxima$x1, spread.x = maxima$x2, tail.x = null)
fit_maxima <- inla(inla.mdata(y, spread.x, tail.x) ~ 1 + x1, family = "bgev", data = maxima_data,
                   control.predictor = list(compute = TRUE))
summary(fit_maxima)
```

    Time used:
        Pre = 0.743, Running = 1.21, Post = 0.109, Total = 2.06 
    Fixed effects:
                 mean    sd 0.025quant 0.5quant 0.975quant  mode kld
    (Intercept) 1.006 0.004      0.998    1.006      1.014 1.006   0
    x1          0.403 0.007      0.390    0.403      0.415 0.403   0

    Model hyperparameters:
                                          mean    sd 0.025quant 0.5quant 0.975quant
    spread for BGEV observations         0.304 0.009      0.288    0.304      0.321
    tail for BGEV observations           0.100 0.021      0.064    0.099      0.146
    beta1 (spread) for BGEV observations 0.183 0.020      0.144    0.183      0.224
                                          mode
    spread for BGEV observations         0.303
    tail for BGEV observations           0.095
    beta1 (spread) for BGEV observations 0.183

    Marginal log-Likelihood:  609.32 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects and hyperparameters

The fit recovers the simulation. The median is $1.006 + 0.403 x_1$,
against $1 + 0.4 x_1$; the spread at $x_2 = 0$ is 0.304, against 0.3;
and the tail parameter is 0.100, against 0.1: each within one and a half
posterior standard deviations of the truth. The coefficient of $x_2$ in
the log spread, `beta1`, is 0.18, against the simulation’s 0.2: its
$N(0, 1/300)$ prior, whose standard deviation is 0.058, pulls it towards
zero.

``` r
rbind(fit_maxima$summary.fixed[, 1:5], fit_maxima$summary.hyperpar[, 1:5])
```

                                              mean          sd 0.025quant
    (Intercept)                          1.0057939 0.004012319 0.99813199
    x1                                   0.4025022 0.006504220 0.38973652
    spread for BGEV observations         0.3040784 0.008509395 0.28787324
    tail for BGEV observations           0.1004279 0.020705086 0.06447949
    beta1 (spread) for BGEV observations 0.1834266 0.020301929 0.14395138
                                           0.5quant 0.975quant
    (Intercept)                          1.00574497  1.0137551
    x1                                   0.40250425  0.4152559
    spread for BGEV observations         0.30389014  0.3213755
    tail for BGEV observations           0.09881882  0.1455769
    beta1 (spread) for BGEV observations 0.18325924  0.2238865

### The spread’s covariate

Without $x_2$, the model gives all the maxima one spread:

``` r
fit_maxima0 <- inla(inla.mdata(y, spread.x, tail.x) ~ 1 + x1, family = "bgev",
                    data = list(y = maxima$y, x1 = maxima$x1, spread.x = null, tail.x = null),
                    control.predictor = list(compute = TRUE))
fit_maxima0$summary.hyperpar[, 1:5]
```

                                       mean          sd 0.025quant   0.5quant
    spread for BGEV observations 0.31792823 0.008661657 0.30113107 0.31783968
    tail for BGEV observations   0.06848806 0.020787257 0.03331708 0.06658433
                                 0.975quant
    spread for BGEV observations  0.3352323
    tail for BGEV observations    0.1141059

``` r
c(with_x2 = fit_maxima$mlik[1, 1], without_x2 = fit_maxima0$mlik[1, 1])
```

       with_x2.log marginal-likelihood (integration) 
                                            608.1732 
    without_x2.log marginal-likelihood (integration) 
                                            569.7473 

Without $x_2$ the tail parameter is 0.068, further from the simulation’s
0.1, and the log marginal likelihood is 38 lower, 569.7 against 608.2:
the data clearly support a spread that changes with $x_2$.

## Annual maxima of the River Calder

Faraway’s analysis asks whether the floods of the River Calder have
grown over the four decades. The model has a linear trend in the median
annual maximum, with time in decades from the water year 1993, the
middle of the series. The flows are in hundreds of cubic metres per
second, so that the default prior of the spread suits them: in cubic
metres per second, its exponential prior with mean 1/3 would hold the
spread, about 60 m$^3$/s, far too small. The fit keeps the
configurations of its integration points (`config = TRUE`), for
posterior samples below.

``` r
calder$flow <- calder$Flow / 100
calder$decade <- (calder$WaterYear - 1993) / 10
null <- matrix(nrow = nrow(calder), ncol = 0)
calder_data <- list(flow = calder$flow, decade = calder$decade, spread.x = null, tail.x = null)
fit_calder <- inla(inla.mdata(flow, spread.x, tail.x) ~ 1 + decade, family = "bgev", data = calder_data,
                   control.predictor = list(compute = TRUE), control.compute = list(config = TRUE))
rbind(fit_calder$summary.fixed[, 1:5], fit_calder$summary.hyperpar[, 1:5])
```

                                       mean         sd   0.025quant    0.5quant
    (Intercept)                  0.58357038 0.03708869 5.174335e-01 0.581367713
    decade                       0.07328954 0.02643665 2.121928e-02 0.073262608
    spread for BGEV observations 0.51205435 0.04926604 4.081400e-01 0.512944647
    tail for BGEV observations   0.02308980 0.03303762 4.126061e-06 0.006202415
                                 0.975quant
    (Intercept)                   0.6621972
    decade                        0.1255305
    spread for BGEV observations  0.5995914
    tail for BGEV observations    0.1152121

The median annual maximum was 58 m$^3$/s in 1993 and grows by 7.3
m$^3$/s a decade, with a 95% credible interval from 2.1 to 12.6. The
posterior probability that it does not grow is 0.003, as in Faraway’s
analysis:

``` r
inla.pmarginal(0, fit_calder$marginals.fixed$decade)
```

    [1] 0.003444464

The fitted values are the posterior of the median annual maximum in each
year (<a href="#fig-calder-median" class="quarto-xref">Figure 3</a>).

``` r
fitted <- fit_calder$summary.fitted.values
calder_fit <- data.frame(WaterYear = calder$WaterYear, median = 100 * fitted[, "0.5quant"],
                         lower = 100 * fitted[, "0.025quant"], upper = 100 * fitted[, "0.975quant"])
ggplot(calder_fit, aes(WaterYear)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), fill = "steelblue", alpha = 0.25) +
    geom_line(aes(y = median), colour = "steelblue") +
    geom_point(aes(y = Flow), data = calder) +
    labs(x = "water year", y = expression("maximum flow" ~ (m^3/s))) +
    theme_minimal()
```

<div id="fig-calder-median">

![](74_extremes_files/figure-commonmark/fig-calder-median-1.svg)

Figure 3: Posterior median and 95% credible interval of the median
annual maximum flow of the River Calder, with the annual maxima.

</div>

With 41 maxima the data say little about the tail parameter, and its PC
prior matters. In this fit the posterior of $\xi$ piles up near the base
model, $\xi = 0$, a Gumbel tail, more than the prior does: its mean is
0.023 and its median 0.006, and its density rises steeply as $\xi$
approaches 0, far beyond the top of
<a href="#fig-calder-tail" class="quarto-xref">Figure 4</a>. The forked
build of R-INLA, and the Julia package, find a heavier tail, with a
posterior mean of 0.12, for reasons given in the section “Official and
forked R-INLA”. The prior density on $[0, 0.5)$ is R-INLA’s
`inla.pc.dgevtail`, renormalised to the interval.

``` r
xi <- seq(0.001, 0.499, length.out = 300)
tail_marginal <- inla.smarginal(fit_calder$marginals.hyperpar[["tail for BGEV observations"]])
tail_densities <- rbind(data.frame(xi = tail_marginal$x, density = tail_marginal$y, curve = "posterior"),
                        data.frame(xi = xi, density = inla.pc.dgevtail(xi, lambda = 7) /
                                       inla.pc.pgevtail(0.5, lambda = 7), curve = "prior"))
ggplot(tail_densities, aes(xi, density, linetype = curve)) +
    geom_line() +
    coord_cartesian(ylim = c(0, 15)) +
    labs(x = expression(xi), y = "density", linetype = NULL) +
    theme_minimal()
```

<div id="fig-calder-tail">

![](74_extremes_files/figure-commonmark/fig-calder-tail-1.svg)

Figure 4: Posterior density of the tail parameter $\xi$ of the annual
maxima of the River Calder, and its PC prior.

</div>

## Return levels

The **$T$-year return level** $z_T$ is the flow that the annual maximum
exceeds with probability $1/T$, its $1 - 1/T$ quantile. With a trend, it
changes from year to year. It depends on the median, the spread and the
tail parameter together, so its posterior comes from joint samples of
the fixed effects and the hyperparameters. R-INLA’s sampler draws the
hyperparameters from the integration points, so they take only the few
values of its grid (Faraway 2020). It chooses the integration points
with R’s random numbers and draws the latent field with the INLA
program’s, so `set.seed()` and the argument `seed` together make the
samples reproducible. Above the GEV’s 0.2 quantile the blended GEV is
the GEV, so the return levels are the GEV’s quantiles.

``` r
set.seed(74)
draws <- inla.posterior.sample(4000, fit_calder, seed = 74L)
coefficients <- t(sapply(draws, function(d) d$latent[c("(Intercept):1", "decade:1"), 1]))
hyper <- t(sapply(draws, function(d) d$hyperpar))
colnames(hyper) <- c("spread", "xi")
calder_gev <- function(year) {
    q <- coefficients[, 1] + coefficients[, 2] * (year - 1993) / 10
    gev_parameters(q, hyper[, "spread"], hyper[, "xi"])
}
```

<a href="#fig-return-levels" class="quarto-xref">Figure 5</a> shows the
return levels of the water year 2013, the last of the series, in cubic
metres per second.

``` r
period <- c(2, 5, 10, 20, 50, 100, 200, 500, 1000)
par_2013 <- calder_gev(2013)
levels_2013 <- sapply(period, function(t) 100 * gev_quantile(1 - 1 / t, par_2013))
return_levels <- data.frame(period = period, t(apply(levels_2013, 2, quantile, c(0.025, 0.5, 0.975))),
                            check.names = FALSE)
ggplot(return_levels, aes(period)) +
    geom_ribbon(aes(ymin = `2.5%`, ymax = `97.5%`), fill = "steelblue", alpha = 0.25) +
    geom_line(aes(y = `50%`), colour = "steelblue") +
    scale_x_log10() +
    labs(x = "return period (years)", y = expression("return level" ~ (m^3/s))) +
    theme_minimal()
return_levels[period %in% c(10, 100, 1000), ]
```

      period      2.5%      50%    97.5%
    3     10  96.51812 113.4809 136.0568
    6    100 151.03565 181.2713 227.6800
    9   1000 217.98276 273.4190 364.5220

<div id="fig-return-levels">

![](74_extremes_files/figure-commonmark/fig-return-levels-1.svg)

Figure 5: Return levels of the annual maximum flow of the River Calder
in the water year 2013, with 95% credible intervals.

</div>

The 100-year return level of 2013 has a posterior median of 181 m$^3$/s,
with a 95% credible interval from 151 to 228 m$^3$/s; the 1000-year
level, 273 m$^3$/s, is less certain still, as it depends more on the
tail. How rare was the flood of 1997, 173 m$^3$/s? The probability that
a year’s maximum exceeds it gives its return period, in the water year
1997 and in 2013:

``` r
gev_survival <- function(y, par) -expm1(-(1 + par$xi * (y - par$mu) / par$sigma)^(-1 / par$xi))
flood <- max(calder$flow)
rbind("1997" = quantile(1 / gev_survival(flood, calder_gev(1997)), c(0.025, 0.5, 0.975)),
      "2013" = quantile(1 / gev_survival(flood, calder_gev(2013)), c(0.025, 0.5, 0.975)))
```

             2.5%       50%   97.5%
    1997 40.47552 113.59680 330.895
    2013 28.18089  78.58027 228.139

In 1997 the flood had a return period of about 110 years, by the
posterior median, with a 95% credible interval from 40 to 330 years; by
2013 the trend had shortened it to about 80 years, from 28 to 230.
Faraway’s estimates, from the posterior means of a GEV fit, were 113
years for 1997 and 71 for 2017.

## Threshold exceedances

For exceedances, the GP’s median is the exponential of the linear
predictor, the quantile link with $\alpha = 0.5$:

``` r
fit_exceedances <- inla(y ~ 1 + x, family = "gp", data = exceedances,
                        control.family = list(control.link = list(quantile = 0.5)),
                        control.predictor = list(compute = TRUE))
rbind(fit_exceedances$summary.fixed[, 1:5], fit_exceedances$summary.hyperpar[, 1:5])
```

                                                mean         sd 0.025quant
    (Intercept)                            0.9831833 0.04253975  0.8991486
    x                                      1.9974930 0.03976358  1.9195189
    Tail parameter for the gp observations 0.2416588 0.03828360  0.1697584
                                            0.5quant 0.975quant
    (Intercept)                            0.9834043  1.0659596
    x                                      1.9974891  2.0754895
    Tail parameter for the gp observations 0.2405551  0.3194057

The coefficients, 0.98 and 2.00, are close to the simulation’s 1 and 2,
and the tail parameter, 0.24 with a 95% credible interval from 0.17 to
0.32, holds the simulation’s 0.3.

The quantile is a choice of parameterisation. Linked to the 0.9
quantile, the model is the same, with the same slope, tail parameter and
marginal likelihood, and only the intercept changes, to the log of the
0.9 quantile at $x = 0$:

``` r
fit_exceedances90 <- inla(y ~ 1 + x, family = "gp", data = exceedances,
                          control.family = list(control.link = list(quantile = 0.9)),
                          control.predictor = list(compute = TRUE))
rbind(fit_exceedances90$summary.fixed[, 1:5], fit_exceedances90$summary.hyperpar[, 1:5])
```

                                                mean         sd 0.025quant
    (Intercept)                            2.3894826 0.04204522  2.3087449
    x                                      1.9974930 0.03976358  1.9195189
    Tail parameter for the gp observations 0.2416588 0.03828359  0.1697584
                                            0.5quant 0.975quant
    (Intercept)                            2.3888599  2.4737802
    x                                      1.9974891  2.0754895
    Tail parameter for the gp observations 0.2405551  0.3194056

``` r
c(median = fit_exceedances$mlik[1, 1], quantile_0.9 = fit_exceedances90$mlik[1, 1])
```

          median.log marginal-likelihood (integration) 
                                             -2557.603 
    quantile_0.9.log marginal-likelihood (integration) 
                                             -2557.603 

The ratio of two quantiles of a GP depends only on its tail parameter,
$q_{0.9}/q_{0.5} = (10^{\xi} - 1)/(2^{\xi} - 1)$, and the exponential of
the difference between the two intercepts agrees with it, at the
posterior mean of $\xi$, to three digits:

``` r
xi_mean <- fit_exceedances$summary.hyperpar[1, "mean"]
c(ratio = (10^xi_mean - 1) / (2^xi_mean - 1),
  intercepts = exp(fit_exceedances90$summary.fixed[1, "mean"] - fit_exceedances$summary.fixed[1, "mean"]))
```

         ratio intercepts 
      4.082510   4.080826 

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
official_fits <- list(maxima = fit_maxima, maxima0 = fit_maxima0, calder = fit_calder,
                      exceedances = fit_exceedances, exceedances90 = fit_exceedances90)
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
forked <- with_rinla_fork(function(maxima, calder, exceedances) {
    bgev <- function(formula, data, ...) {
        inla(formula, family = "bgev", data = data, control.predictor = list(compute = TRUE), ...)
    }
    gp <- function(quantile) {
        inla(y ~ 1 + x, family = "gp", data = exceedances,
             control.family = list(control.link = list(quantile = quantile)),
             control.predictor = list(compute = TRUE))
    }
    null <- matrix(nrow = nrow(maxima), ncol = 0)
    null_calder <- matrix(nrow = nrow(calder), ncol = 0)
    fits <- list(maxima = bgev(inla.mdata(y, spread.x, tail.x) ~ 1 + x1,
                               list(y = maxima$y, x1 = maxima$x1, spread.x = maxima$x2, tail.x = null)),
                 maxima0 = bgev(inla.mdata(y, spread.x, tail.x) ~ 1 + x1,
                                list(y = maxima$y, x1 = maxima$x1, spread.x = null, tail.x = null)),
                 calder = bgev(inla.mdata(flow, spread.x, tail.x) ~ 1 + decade,
                               list(flow = calder$flow, decade = calder$decade, spread.x = null_calder,
                                    tail.x = null_calder), control.compute = list(config = TRUE)),
                 exceedances = gp(0.5),
                 exceedances90 = gp(0.9))
    list(fits = fits, build = rinla_build())
}, maxima = maxima, calder = calder, exceedances = exceedances)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) {
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(t(ifelse(differences == 0, "0", sprintf("%.1e", differences))), align = "r")
```

|  | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|
| maxima | -4.5e-02 | 2.0e-02 | 1.2e-01 |
| maxima0 | -4.2e-03 | 2.9e-03 | 7.6e-03 |
| calder | 1.5e-01 | 9.0e-02 | 1.4e+00 |
| exceedances | -9.4e-09 | 2.9e-09 | 1.9e-09 |
| exceedances90 | -5.4e-09 | 5.2e-09 | 1.1e-08 |

The two builds agree to within $2 \times 10^{-8}$ for the generalised
Pareto models. The blended GEV models differ, most for the River Calder,
whose tail parameter has a posterior mean of 0.023 in the official build
and 0.121 in the forked one, 1.4 posterior standard deviations apart.
Two fixes, of the likelihood’s curvature in the Gaussian approximations,
account for the differences:

- The blended GEV’s log likelihood is not concave in the linear
  predictor everywhere, so its curvature,
  $-\partial^2 \log p(y \mid \eta) / \partial \eta^2$, can be negative.
  R-INLA’s option `cmin` bounds the curvatures from below. Its default,
  $-\infty$, means no bound, and so it works on Linux; but on macOS,
  where these vignettes are rendered, the official program takes the
  default for its adaptive mode, which bounds negative curvatures at 0
  ([R-INLA bug
  054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)).
- Without the bound, the precision of the Gaussian approximation is not
  positive definite at some values of the hyperparameters, and the
  program aborts there; the forked build takes such a step with the
  curvature bounded at 0, and continues ([R-INLA bug
  125](https://github.com/ecorecipes/r-inla/tree/fix/125-unbounded-curvature-newton-abort)).

A build of the official program with these two fixes alone reproduces
the forked build’s fits of the three blended GEV models to within
$2 \times 10^{-5}$ posterior standard deviations.

## Summary

In this vignette we:

1.  Wrote the GEV in terms of a quantile and a spread, and saw how the
    blended GEV replaces its lower tail with a Gumbel’s.
2.  Fitted the blended GEV to simulated block maxima, with covariates in
    the location and in the spread (`inla.mdata`), and recovered the
    simulation’s parameters.
3.  Fitted a trend to the annual maximum flows of the River Calder,
    rescaled to suit the default priors, and looked at the part the PC
    prior plays in the posterior of the tail parameter.
4.  Computed return levels and return periods, with credible intervals,
    from joint posterior samples.
5.  Fitted the generalised Pareto distribution to simulated threshold
    exceedances with the quantile link, and saw that the choice of
    quantile changes only the intercept.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-castrocamilo2024blended" class="csl-entry">

Castro-Camilo, Daniela. 2024. *Blended GEV: A Tutorial Using R-INLA*.
R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/bGEVtutorial1-2.Rmd>.

</div>

<div id="ref-castrocamilo2022practical" class="csl-entry">

Castro-Camilo, Daniela, Raphaël Huser, and Håvard Rue. 2022. “Practical
Strategies for Generalized Extreme Value-Based Regression Models for
Extremes.” *Environmetrics* 33 (6): e2742.
<https://doi.org/10.1002/env.2742>.

</div>

<div id="ref-coles2001introduction" class="csl-entry">

Coles, Stuart. 2001. *An Introduction to Statistical Modeling of Extreme
Values*. Springer London. <https://doi.org/10.1007/978-1-4471-3675-0>.

</div>

<div id="ref-davison1990models" class="csl-entry">

Davison, A. C., and R. L. Smith. 1990. “Models for Exceedances over High
Thresholds.” *Journal of the Royal Statistical Society Series B:
Statistical Methodology* 52 (3): 393–425.
<https://doi.org/10.1111/j.2517-6161.1990.tb01796.x>.

</div>

<div id="ref-faraway2020extreme" class="csl-entry">

Faraway, Julian. 2020. *Extreme Values Using INLA*. Brinla examples.
<https://julianfaraway.github.io/brinla/examples/gev.html>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

</div>

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

</div>

<div id="ref-nrfa2026calder" class="csl-entry">

National River Flow Archive. 2026. *74006 – Calder at Calder Hall*. UK
Centre for Ecology & Hydrology.
<https://nrfa.ceh.ac.uk/data/station/info/74006>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-opitz2018inla" class="csl-entry">

Opitz, Thomas, Raphaël Huser, Haakon Bakka, and Håvard Rue. 2018. “INLA
Goes Extreme: Bayesian Tail Regression for the Estimation of High
Spatio-Temporal Quantiles.” *Extremes* 21 (3): 441–62.
<https://doi.org/10.1007/s10687-018-0324-x>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
