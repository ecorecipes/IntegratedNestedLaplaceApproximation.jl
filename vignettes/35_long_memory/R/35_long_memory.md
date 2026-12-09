# Long memory with fractional Gaussian noise in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Hyperparameters](#hyperparameters)
  - [Autocorrelations](#autocorrelations)
- [The Nile’s minima](#the-niles-minima)
- [The prior of the Hurst exponent](#the-prior-of-the-hurst-exponent)
- [Temperatures over two thousand
  years](#temperatures-over-two-thousand-years)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

In many series, such as temperatures, river flows and financial
volatilities, correlations between observations far apart in time decay
slowly, as a power of the lag rather than exponentially. **Fractional
Gaussian noise** (fGn) is the stationary Gaussian process with this
**long memory** (Mandelbrot and Van Ness 1968): with Hurst exponent
$H \in (0, 1)$ and variance $\sigma^2$, its autocorrelation at lag $k$
is

$$\rho(k) = \tfrac{1}{2}\left(|k + 1|^{2H} - 2|k|^{2H} + |k - 1|^{2H}\right),$$

which decays as $H(2H - 1)\, k^{2H - 2}$ for large $k$. $H = 1/2$ gives
white noise, and $H > 1/2$ positive correlations that decay more slowly
the closer $H$ is to 1. The precision matrix of fGn is dense, which
makes it expensive to fit; Sørbye et al. (2019) approximate it, for
$H \geq 1/2$, by a weighted sum of four independent AR(1) processes,

$$x_t = \sum_{k=1}^{4} \sqrt{w_k}\, z_{k,t}, \qquad z_{k,t} = \phi_k z_{k,t-1} + \sqrt{1 - \phi_k^2}\, \varepsilon_{k,t},$$

whose coefficients $\phi_k$ and weights $w_k$ are functions of $H$
fitted to match fGn’s autocorrelations. The sum is a Gaussian Markov
random field, so that fGn becomes a latent effect,
`f(t, model = "fgn")`, at a cost linear in the length of the series. Its
Hurst exponent has a penalised complexity (PC) prior (Sørbye and Rue
2018), which shrinks towards white noise.

| Process | Autocorrelation at lag $k$ | R-INLA |
|:---|:---|:---|
| AR(1) | $\phi^k$, exponential decay | `f(t, model = "ar1")` |
| fractional Gaussian noise | $\approx H(2H - 1)\, k^{2H - 2}$, power-law decay | `f(t, model = "fgn")` |
| random walk | not stationary | `f(t, model = "rw1")` |

The vignette follows Sørbye et al. (2019) and Sørbye and Rue (2018): it
recovers $H$ from a simulated series, fits the classic long-memory
series of the Nile’s yearly minima (Hurst 1951; Beran 1994), and
compares fGn with the AR(1) and random walk models that Gómez-Rubio
(2020, sec. 8.2) fit to a reconstruction of the temperatures of the
Northern Hemisphere over two thousand years (Anders Moberg et al. 2005;
A. Moberg et al. 2005). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al.
2026, 2017; van Niekerk et al. 2023), in R (R Core Team 2026), and the
figures are drawn with ggplot2 (Wickham 2016). The [Julia
vignette](../35_long_memory.qmd) fits the same models with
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

The vignettes’ `generate_data.jl` simulates 1,000 values of fGn with
$H = 0.8$ and variance 1, exactly, from the Cholesky factor of its
covariance matrix.

``` r
simulated <- read.csv("../fgn.csv")
c(n = nrow(simulated), mean = mean(simulated$y), sd = sd(simulated$y))
```

               n         mean           sd 
    1000.0000000    0.3722629    0.9660350 

The sample mean, 0.37, is far from zero for 1,000 values: under long
memory, the mean of a series converges slowly. The yearly minima of the
Nile at the Roda gauge near Cairo, from 622 to 1284, are a classic
long-memory series (Beran 1994, dataset 1); the Nile’s long records led
Hurst (1951) to the persistence that the Hurst exponent measures. They
come with the R package longmemo, which is licensed under the GPL, so
they are not part of this repository: this vignette downloads them, at a
fixed commit, and writes the CSV file that the Julia vignette reads
(render this vignette first). We divide the levels by 100, which brings
their standard deviation to about 0.9, the scale for which the default
priors of the precisions are meant.

``` r
longmemo <- "https://raw.githubusercontent.com/cran/longmemo/9591602368ba3aea74489e35e3bb341e1525f7e0"
if (!file.exists("../NileMin.R")) {
    download.file(paste0(longmemo, "/data/NileMin.R"), "../NileMin.R", quiet = TRUE)
}
nile <- local({
    source("../NileMin.R", local = TRUE)
    data.frame(year = 621 + seq_along(NileMin), minimum = as.numeric(NileMin))
})
write.csv(nile, "../nile.csv", row.names = FALSE)
nile$level <- nile$minimum / 100
summary(nile)
```

          year           minimum         level      
     Min.   : 622.0   Min.   : 935   Min.   : 9.35  
     1st Qu.: 787.5   1st Qu.:1094   1st Qu.:10.94  
     Median : 953.0   Median :1148   Median :11.48  
     Mean   : 953.0   Mean   :1148   Mean   :11.48  
     3rd Qu.:1118.5   3rd Qu.:1205   3rd Qu.:12.05  
     Max.   :1284.0   Max.   :1466   Max.   :14.66  

The reconstruction of Anders Moberg et al. (2005) combines tree rings
with lake and ocean sediments of lower resolution, and gives the annual
temperatures of the Northern Hemisphere from AD 1 to 1979, as anomalies
from the mean of 1961-90. NOAA’s World Data Service for Paleoclimatology
publishes it (A. Moberg et al. 2005), asking users to cite it, without a
licence, so this vignette downloads it too.

``` r
noaa <- "https://www.ncei.noaa.gov/pub/data/paleo/contributions_by_author/moberg2005/nhtemp-moberg2005.txt"
if (!file.exists("../nhtemp-moberg2005.txt")) {
    download.file(noaa, "../nhtemp-moberg2005.txt", quiet = TRUE)
}
lines <- readLines("../nhtemp-moberg2005.txt", encoding = "UTF-8")
moberg <- read.table(text = lines[grep("^Year", lines):length(lines)], header = TRUE)[, c("Year", "T")]
names(moberg) <- c("year", "temperature")
write.csv(moberg, "../moberg.csv", row.names = FALSE)
summary(moberg)
```

          year         temperature     
     Min.   :   1.0   Min.   :-1.2634  
     1st Qu.: 495.5   1st Qu.:-0.4890  
     Median : 990.0   Median :-0.3528  
     Mean   : 990.0   Mean   :-0.3537  
     3rd Qu.:1484.5   3rd Qu.:-0.2079  
     Max.   :1979.0   Max.   : 0.3717  

``` r
ggplot(moberg, aes(year, temperature)) +
    geom_line(linewidth = 0.3) +
    labs(x = "year", y = "temperature anomaly (K)") +
    theme_minimal()
```

<div id="fig-moberg">

![](35_long_memory_files/figure-commonmark/fig-moberg-1.svg)

Figure 1: Reconstructed annual temperatures of the Northern Hemisphere,
as anomalies from the mean of 1961-90.

</div>

The reconstruction shows the warm period around AD 1000, the cold one
around 1600, and the warming of the twentieth century
(<a href="#fig-moberg" class="quarto-xref">Figure 1</a>).

## The model

Each series is observed directly, $y_t = \beta_0 + x_t$, where $x_t$ is
an fGn process with marginal precision $\tau$ and Hurst exponent $H$. In
R-INLA this is a Gaussian likelihood whose precision is fixed at a large
value, $e^{12}$, so that the observations equal the linear predictor up
to negligible noise. The precision $\tau$ has a PC prior with
$P(\tau^{-1/2} > 3) = 0.01$, and $H$ one with $P(H > 0.9) = 0.1$,
R-INLA’s defaults (Sørbye and Rue 2018). The AR(1) models below get the
same prior on their marginal precision, so that the models differ only
in their correlations.

``` r
exact <- list(hyper = list(prec = list(initial = 12, fixed = TRUE)))
pc_precision <- list(prec = list(prior = "pc.prec", param = c(3, 0.01)))
```

## Fitting the model

``` r
fit_fgn <- inla(y ~ 1 + f(t, model = "fgn"), data = simulated, control.family = exact)
summary(fit_fgn)
```

    Time used:
        Pre = 4.88, Running = 4.12, Post = 0.378, Total = 9.37 
    Fixed effects:
                 mean    sd 0.025quant 0.5quant 0.975quant  mode kld
    (Intercept) 0.341 0.198     -0.051    0.341      0.732 0.341   0

    Random effects:
      Name    Model
        t FGN model

    Model hyperparameters:
                     mean    sd 0.025quant 0.5quant 0.975quant  mode
    Precision for t 1.025 0.072      0.890    1.023      1.171 1.020
    H for t         0.765 0.021      0.723    0.764      0.806 0.764

    Marginal log-Likelihood:  -1283.35 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Hyperparameters

``` r
fit_fgn$summary.hyperpar[, 1:5]
```

                         mean         sd 0.025quant  0.5quant 0.975quant
    Precision for t 1.0248356 0.07150132  0.8896979 1.0228952  1.1710630
    H for t         0.7645229 0.02109981  0.7234312 0.7644036  0.8063254

The posterior recovers the simulation’s values: $H = 0.8$ lies in the
95% credible interval, from 0.72 to 0.81, around a posterior mean of
0.76, and the precision’s interval, from 0.89 to 1.17, holds 1.

### Autocorrelations

``` r
fit_ar1 <- inla(y ~ 1 + f(t, model = "ar1", hyper = pc_precision), data = simulated, control.family = exact)
fit_ar1$summary.hyperpar[, 1:5]
```

                         mean         sd 0.025quant  0.5quant 0.975quant
    Precision for t 1.0701761 0.05714985  0.9606523 1.0691401   1.185591
    Rho for t       0.4196289 0.02868582  0.3627641 0.4197802   0.475662

``` r
c(fgn = fit_fgn$mlik[1, 1], ar1 = fit_ar1$mlik[1, 1])
```

    fgn.log marginal-likelihood (integration) 
                                    -1283.789 
    ar1.log marginal-likelihood (integration) 
                                    -1298.368 

The AR(1) model has a lag-one correlation of 0.42, and a log marginal
likelihood 15 below the fGn model’s.

``` r
lags <- 0:100
autocorrelations <- function(y, fgn, ar1, lags) {
    H <- fgn$summary.hyperpar[2, "mean"]
    rho <- ar1$summary.hyperpar[2, "mean"]
    rbind(data.frame(lag = lags, model = "empirical", acf = drop(acf(y, lag.max = max(lags), plot = FALSE)$acf)),
          data.frame(lag = lags, model = "fGn", acf = unlist(inla.fgn(H, lag.max = max(lags))[, -1])),
          data.frame(lag = lags, model = "AR(1)", acf = rho^lags))
}
```

``` r
ggplot(autocorrelations(simulated$y, fit_fgn, fit_ar1, lags), aes(lag, acf, colour = model, linetype = model)) +
    geom_line() +
    scale_linetype_manual(values = c("empirical" = "solid", "fGn" = "dashed", "AR(1)" = "dashed")) +
    labs(x = "lag", y = "autocorrelation", colour = NULL, linetype = NULL) +
    theme_minimal() +
    theme(legend.position = "top")
```

<div id="fig-acf-simulated">

![](35_long_memory_files/figure-commonmark/fig-acf-simulated-1.svg)

Figure 2: Autocorrelations of the simulated series: empirical, and of
the fitted fGn and AR(1) models at their posterior means of $H$ and
$\phi$.

</div>

The fGn model follows the empirical autocorrelations, which stay
positive for dozens of lags, while the AR(1)’s vanish within ten
(<a href="#fig-acf-simulated" class="quarto-xref">Figure 2</a>). At long
lags the empirical autocorrelations are below the model’s: computed
around the sample mean, they are biased downwards for long-memory
series.

## The Nile’s minima

Sørbye et al. (2019) fit fGn to the Nile’s minima and estimate
$H \approx 0.83$, as the exact model’s maximum likelihood estimate does.
We fit it and an AR(1) model:

``` r
fit_nile <- function(formula) inla(formula, data = nile, control.family = exact)
nile_fits <- list(fGn = fit_nile(level ~ 1 + f(year, model = "fgn")),
                  "AR(1)" = fit_nile(level ~ 1 + f(year, model = "ar1", hyper = pc_precision)))
sapply(nile_fits, function(fit) fit$mlik[1, 1])
```

      fGn.log marginal-likelihood (integration) 
                                      -711.1289 
    AR(1).log marginal-likelihood (integration) 
                                      -737.5527 

``` r
nile_fits$fGn$summary.hyperpar[, 1:5]
```

                            mean        sd 0.025quant  0.5quant 0.975quant
    Precision for year 1.2526485 0.1453933  0.9817649 1.2473701  1.5530646
    H for year         0.8328832 0.0236583  0.7857961 0.8331579  0.8785378

``` r
nile_fits[["AR(1)"]]$summary.hyperpar[, 1:5]
```

                            mean         sd 0.025quant 0.5quant 0.975quant
    Precision for year 1.2653537 0.09802958  1.0795594 1.262865  1.4652254
    Rho for year       0.5774604 0.03159987  0.5141194 0.577888  0.6384243

The posterior mean of $H$ is 0.83, with a 95% credible interval from
0.79 to 0.88, and the fGn model’s log marginal likelihood is 26 above
the AR(1)’s.

``` r
ggplot(autocorrelations(nile$level, nile_fits$fGn, nile_fits[["AR(1)"]], lags),
       aes(lag, acf, colour = model, linetype = model)) +
    geom_line() +
    scale_linetype_manual(values = c("empirical" = "solid", "fGn" = "dashed", "AR(1)" = "dashed")) +
    labs(x = "lag (years)", y = "autocorrelation", colour = NULL, linetype = NULL) +
    theme_minimal() +
    theme(legend.position = "top")
```

<div id="fig-acf-nile">

![](35_long_memory_files/figure-commonmark/fig-acf-nile-1.svg)

Figure 3: Autocorrelations of the Nile’s yearly minima: empirical, and
of the fitted fGn and AR(1) models at their posterior means of $H$ and
$\phi$.

</div>

As for the simulated series, the AR(1) model cannot keep the
correlations between years decades apart
(<a href="#fig-acf-nile" class="quarto-xref">Figure 3</a>).

## The prior of the Hurst exponent

The PC prior for $H$ shrinks towards white noise, $H = 1/2$, and its
parameters set the probability of strong persistence,
$P(H > U) = \alpha$ (Sørbye and Rue 2018). With $P(H > 0.9) = 0.5$
instead of 0.1, the prior allows more persistence:

``` r
fit_prior <- fit_nile(level ~ 1 + f(year, model = "fgn", hyper = list(H = list(prior = "pcfgnh", param = c(0.9, 0.5)))))
fit_prior$summary.hyperpar[, 1:5]
```

                            mean         sd 0.025quant  0.5quant 0.975quant
    Precision for year 1.2357815 0.14725989  0.9612027 1.2305083  1.5397039
    H for year         0.8360931 0.02376884  0.7887874 0.8363763  0.8819373

``` r
hurst <- rbind(data.frame(inla.smarginal(nile_fits$fGn$marginals.hyperpar[["H for year"]]),
                          prior = "P(H > 0.9) = 0.1"),
               data.frame(inla.smarginal(fit_prior$marginals.hyperpar[["H for year"]]), prior = "P(H > 0.9) = 0.5"))
ggplot(hurst, aes(x, y, colour = prior)) +
    geom_line() +
    labs(x = "H", y = "posterior density", colour = NULL) +
    theme_minimal() +
    theme(legend.position = "top")
```

<div id="fig-hurst">

![](35_long_memory_files/figure-commonmark/fig-hurst-1.svg)

Figure 4: Posterior densities of the Hurst exponent of the Nile’s
minima, with the PC prior $P(H > 0.9) = 0.1$ (the default) and
$P(H > 0.9) = 0.5$.

</div>

The posterior mean of $H$ moves only from 0.833 to 0.836: 663 years of
data dominate the prior
(<a href="#fig-hurst" class="quarto-xref">Figure 4</a>).

## Temperatures over two thousand years

Gómez-Rubio (2020, sec. 8.2) fit AR(1) and random walk models to the
temperature reconstruction. We fit those and fGn, all observed directly:

``` r
fit_temperature <- function(formula) inla(formula, data = moberg, control.family = exact)
temperature_fits <- list(fGn = fit_temperature(temperature ~ 1 + f(year, model = "fgn")),
                         "AR(1)" = fit_temperature(temperature ~ 1 + f(year, model = "ar1", hyper = pc_precision)),
                         "random walk" = fit_temperature(temperature ~ 1 + f(year, model = "rw1")))
sapply(temperature_fits, function(fit) fit$mlik[1, 1])
```

            fGn.log marginal-likelihood (integration) 
                                             1768.634 
          AR(1).log marginal-likelihood (integration) 
                                             1903.051 
    random walk.log marginal-likelihood (integration) 
                                             1857.325 

``` r
temperature_fits$fGn$summary.hyperpar[, 1:5]
```

                            mean           sd 0.025quant  0.5quant 0.975quant
    Precision for year 0.7986043 0.0884273838  0.6273488 0.7975642  0.9738916
    H for year         0.9983570 0.0001841197  0.9979920 0.9983592  0.9987135

``` r
temperature_fits[["AR(1)"]]$summary.hyperpar[, 1:5]
```

                             mean          sd 0.025quant   0.5quant 0.975quant
    Precision for year 20.3598884 2.114021331 16.3983972 20.2908721 24.7087488
    Rho for year        0.9099565 0.009338368  0.8908103  0.9102392  0.9275189

This time the AR(1) model has the largest log marginal likelihood, 134
above fGn’s and 46 above the random walk’s. The fGn model’s $H$ runs to
0.998, close to its upper limit of 1, with a standard deviation of the
process, $\tau^{-1/2} \approx 1.1$ K, five times the series’ 0.22 K:
signs that it does not fit.

``` r
ggplot(autocorrelations(moberg$temperature, temperature_fits$fGn, temperature_fits[["AR(1)"]], 0:200),
       aes(lag, acf, colour = model, linetype = model)) +
    geom_line() +
    scale_linetype_manual(values = c("empirical" = "solid", "fGn" = "dashed", "AR(1)" = "dashed")) +
    labs(x = "lag (years)", y = "autocorrelation", colour = NULL, linetype = NULL) +
    theme_minimal() +
    theme(legend.position = "top")
```

<div id="fig-acf-temperature">

![](35_long_memory_files/figure-commonmark/fig-acf-temperature-1.svg)

Figure 5: Autocorrelations of the temperature reconstruction up to 200
years: empirical, and of the fitted fGn and AR(1) models at their
posterior means of $H$ and $\phi$.

</div>

The reconstruction’s autocorrelations fall from 1 to about 0.5 within
ten years, and then decay slowly, to about 0.3 at a century: strong
persistence from year to year on top of a long memory
(<a href="#fig-acf-temperature" class="quarto-xref">Figure 5</a>). fGn
ties the two together through its single parameter: to match the
correlation of about 0.9 between neighbouring years, it needs $H$ near
1, which keeps all its correlations near 1. The AR(1) model matches the
persistence from year to year and leaves the long memory unexplained,
which the marginal likelihood penalises less. A long-memory model for
this series needs a second, short-memory component.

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
official_fits <- list(sim_fgn = fit_fgn, sim_ar1 = fit_ar1, nile_fgn = nile_fits$fGn, nile_ar1 = nile_fits[["AR(1)"]],
                      nile_prior = fit_prior, temperature_fgn = temperature_fits$fGn,
                      temperature_ar1 = temperature_fits[["AR(1)"]], temperature_rw1 = temperature_fits[["random walk"]])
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
forked <- with_rinla_fork(function(simulated, nile, moberg, exact, pc_precision) {
    fit <- function(formula, data) inla(formula, data = data, control.family = exact)
    fits <- list(sim_fgn = fit(y ~ 1 + f(t, model = "fgn"), simulated),
                 sim_ar1 = fit(y ~ 1 + f(t, model = "ar1", hyper = pc_precision), simulated),
                 nile_fgn = fit(level ~ 1 + f(year, model = "fgn"), nile),
                 nile_ar1 = fit(level ~ 1 + f(year, model = "ar1", hyper = pc_precision), nile),
                 nile_prior = fit(level ~ 1 + f(year, model = "fgn",
                                                  hyper = list(H = list(prior = "pcfgnh", param = c(0.9, 0.5)))), nile),
                 temperature_fgn = fit(temperature ~ 1 + f(year, model = "fgn"), moberg),
                 temperature_ar1 = fit(temperature ~ 1 + f(year, model = "ar1", hyper = pc_precision), moberg),
                 temperature_rw1 = fit(temperature ~ 1 + f(year, model = "rw1"), moberg))
    list(fits = fits, build = rinla_build())
}, simulated = simulated, nile = nile, moberg = moberg, exact = exact, pc_precision = pc_precision)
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
| sim_fgn | -7.7e-05 | 5.0e-05 | 9.2e-05 |
| sim_ar1 | -8.7e-05 | 1.5e-06 | 3.9e-06 |
| nile_fgn | 3.3e-02 | 1.3e-03 | 9.7e-04 |
| nile_ar1 | 3.3e-02 | 1.8e-04 | 6.9e-04 |
| nile_prior | 3.1e-02 | 6.6e-04 | 4.9e-03 |
| temperature_fgn | 3.8e-01 | 8.8e-02 | 7.4e-01 |
| temperature_ar1 | 7.0e-06 | 3.5e-07 | 3.2e-06 |
| temperature_rw1 | 7.3e-06 | 1.3e-05 | 1.5e-07 |

The differences are below 0.04 in the log marginal likelihoods and
$5 \times 10^{-3}$ posterior standard deviations, except in the fGn
model of the temperatures, whose $H$ lies at the edge of its range,
0.998: there they reach 0.74 posterior standard deviations, and 0.38 in
the log marginal likelihood. Refits with the official program plus one
fix show that nearly all come from the fix of the log posterior of the
hyperparameters for all-Gaussian data, which R-INLA took from an
expansion of the likelihood whose terms cancel ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
and the rest, below $10^{-4}$ posterior standard deviations and
$3 \times 10^{-4}$ in the log marginal likelihoods, from the skewness
correction of the hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).

## Summary

In this vignette we:

1.  Simulated fractional Gaussian noise and recovered its Hurst exponent
    and precision, with the approximation of fGn by four AR(1)
    processes.
2.  Compared fGn with an AR(1) model, by their log marginal likelihoods
    and autocorrelations, on the simulated series and on the Nile’s
    minima, where fGn fits better.
3.  Changed the PC prior of the Hurst exponent, which the Nile’s data
    dominate.
4.  Compared fGn, AR(1) and random walk models on a reconstruction of
    two thousand years of temperatures, where fGn alone does not fit.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-beran1994statistics" class="csl-entry">

Beran, Jan. 1994. *Statistics for Long-Memory Processes*. Chapman &
Hall. <https://doi.org/10.1201/9780203738481>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-hurst1951long" class="csl-entry">

Hurst, H. E. 1951. “Long-Term Storage Capacity of Reservoirs.”
*Transactions of the American Society of Civil Engineers* 116 (1):
770–99. <https://doi.org/10.1061/TACEAT.0006518>.

</div>

<div id="ref-mandelbrot1968fractional" class="csl-entry">

Mandelbrot, Benoit B., and John W. Van Ness. 1968. “Fractional Brownian
Motions, Fractional Noises and Applications.” *SIAM Review* 10 (4):
422–37. <https://doi.org/10.1137/1010093>.

</div>

<div id="ref-moberg2005highly" class="csl-entry">

Moberg, Anders, Dmitry M. Sonechkin, Karin Holmgren, Nina M. Datsenko,
and Wibjörn Karlén. 2005. “Highly Variable Northern Hemisphere
Temperatures Reconstructed from Low- and High-Resolution Proxy Data.”
*Nature* 433 (7026): 613–17. <https://doi.org/10.1038/nature03265>.

</div>

<div id="ref-moberg2005noaa" class="csl-entry">

Moberg, A., D. M. Sonechkin, K. Holmgren, N. M. Datsenko, and W. Karlén.
2005. *NOAA/WDS Paleoclimatology - Moberg Et Al. 2005 2,000-Year
Northern Hemisphere Temperature Reconstruction*. NOAA National Centers
for Environmental Information (dataset).
<https://doi.org/10.25921/gbqt-n927>.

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

<div id="ref-sorbye2019approximate" class="csl-entry">

Sørbye, Sigrunn H., Eirik Myrvoll-Nilsen, and Håvard Rue. 2019. “An
Approximate Fractional Gaussian Noise Model with $\mathcal{O}(n)$
Computational Cost.” *Statistics and Computing* 29 (4): 821–33.
<https://doi.org/10.1007/s11222-018-9843-1>.

</div>

<div id="ref-sorbye2018fractional" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2018. “Fractional Gaussian
Noise: Prior Specification and Model Comparison.” *Environmetrics* 29
(5–6): e2457. <https://doi.org/10.1002/env.2457>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
