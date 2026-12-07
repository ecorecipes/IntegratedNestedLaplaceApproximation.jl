# Smoothing with random walks in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The precisions](#the-precisions)
  - [The fitted curves](#the-fitted-curves)
- [The prior on smoothness and
  `scale.model`](#the-prior-on-smoothness-and-scalemodel)
- [Binning and irregular locations](#binning-and-irregular-locations)
  - [Credible bands](#credible-bands)
- [Regression splines and P-splines](#regression-splines-and-p-splines)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

**Nonparametric regression** estimates a smooth function $f$ in

$$y_i = f(x_i) + \varepsilon_i, \qquad \varepsilon_i \sim N(0, 1/\tau_\varepsilon),$$

without choosing its form in advance. In a Bayesian analysis with
integrated nested Laplace approximations, $f$ is a latent Gaussian
field: its values $f_j = f(s_j)$ at the ordered distinct values
$s_1 < \dots < s_m$ of the covariate get a **random walk** prior, which
penalises roughness (Fahrmeir and Lang 2001; Rue and Held 2005, ch. 3).
The first-order random walk (RW1) makes the increments independent, and
the second-order one (RW2) the second differences:

$$f_{j+1} - f_j \sim N(0, 1/\tau_f), \qquad
f_{j+1} - 2 f_j + f_{j-1} \sim N(0, 1/\tau_f),$$

for equally spaced values. The precision $\tau_f$ controls the
smoothness: the larger it is, the closer the RW1 is to a constant and
the RW2 to a straight line. The posterior mean of an RW2 model is close
to a cubic smoothing spline (Wang et al. 2018, ch. 7). For values that
are not equally spaced, R-INLA weights the increments by the spacing;
its RW2 is then the approximation of Lindgren and Rue (2008) to an
integrated Wiener process, and its continuous RW2 (`crw2`) represents
that process at the values exactly, with the function’s derivatives as
extra nodes.

| Model | Prior on $f$ | R-INLA |
|:---|:---|:---|
| RW1 | independent increments | `f(x, model = "rw1")` |
| RW2 | independent second differences | `f(x, model = "rw2")` |
| continuous RW2 | integrated Wiener process, with derivatives | `f(x, model = "crw2")` |

The vignette follows the smoothing examples of Wang et al. (2018,
ch. 7), a curve whose wiggliness varies, simulated as in their book, and
the analysis of the LIDAR data in Gómez-Rubio (2020, secs 9.2–9.3). The
LIDAR data (Holst et al. 1996) are a classic example of Ruppert et al.
(2003), distributed with the R package HRW of Harezlak et al. (2018).
The models are fitted with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et
al. 2023) and R (R Core Team 2026), with the B-spline bases of the
splines package, a penalised regression spline of mgcv (Wood 2017) for
comparison, and figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../27_random_walk_smoothing.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(ggplot2)
library(splines)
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

The simulated curve is that of Wang et al. (2018, ch. 7),
$f(x) = \sin^3(2\pi x^3)$, at 100 equally spaced points of $[0, 1]$,
observed with noise of standard deviation 0.2. It is flat on the left
and oscillates faster and faster on the right. The file `simulated.csv`,
written by the vignettes’ `generate_data.jl`, keeps the true $f$ too.

``` r
simulated <- read.csv("../simulated.csv")
head(simulated, 3)
```

             x f       y
    1 0.000000 0 -0.3418
    2 0.010101 0  0.0096
    3 0.020202 0  0.1782

The LIDAR data are distributed with HRW under the GNU General Public
License, so they are not part of this repository: this vignette reads
them from HRW’s repository, at a fixed commit, and writes the CSV file
that the Julia vignette reads (render this vignette first), with doubles
to 17 significant digits.

``` r
hrw <- "https://raw.githubusercontent.com/cran/HRW/7523baf30b74f8a95143c54377b5a5dfa208d4db"
load(url(paste0(hrw, "/data/lidar.rda")))
write_csv17 <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
write_csv17(lidar, "../lidar.csv")
head(lidar, 3)
```

      range    logratio
    1   390 -0.05035573
    2   391 -0.06009706
    3   393 -0.04190091

In 221 pulses of a LIDAR experiment, `range` is the distance that the
light travelled before it was reflected back, and `logratio` the log of
the ratio of the light received from two lasers (Holst et al. 1996). The
distances are distinct whole numbers from 390 to 720, one or two apart:

``` r
c(pulses = nrow(lidar), distinct = length(unique(lidar$range)), range(lidar$range))
```

      pulses distinct                   
         221      221      390      720 

``` r
table(diff(lidar$range))
```


      1   2 
    110 110 

## The model

The simulated responses are the curve plus Gaussian noise, and the curve
gets an RW1 or an RW2 prior at the 100 values of $x$. As Wang et al.
(2018), we leave out the intercept and let the random walk carry the
level of the curve: by default R-INLA constrains a random walk to sum to
zero (`constr = TRUE`), which needs an intercept beside it, and
`constr = FALSE` removes the constraint. `scale.model = TRUE` scales the
random walks so that their precisions mean the same whatever the units
of $x$ (Sørbye and Rue 2014), which the section on the prior below
explains. Both precisions keep R-INLA’s default
$\text{Gamma}(1, 5 \times 10^{-5})$ priors.

## Fitting the model

``` r
fit_rw1 <- inla(y ~ -1 + f(x, model = "rw1", constr = FALSE, scale.model = TRUE), data = simulated)
fit_rw2 <- inla(y ~ -1 + f(x, model = "rw2", constr = FALSE, scale.model = TRUE), data = simulated)
summary(fit_rw2)
```

    Time used:
        Pre = 1.62, Running = 0.619, Post = 0.0288, Total = 2.27 
    Random effects:
      Name    Model
        x RW2 model

    Model hyperparameters:
                                              mean    sd 0.025quant 0.5quant
    Precision for the Gaussian observations 23.962 4.054     16.876   23.659
    Precision for x                          0.697 0.426      0.203    0.593
                                            0.975quant   mode
    Precision for the Gaussian observations      32.79 23.119
    Precision for x                               1.81  0.433

    Marginal log-Likelihood:  -397.13 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### The precisions

The posterior medians of the noise’s standard deviation,
$1/\sqrt{\tau_\varepsilon}$, and of the random walks’ precisions:

``` r
precisions <- function(fit) {
    median <- fit$summary.hyperpar[, "0.5quant"]
    c(noise_sd = 1 / sqrt(median[1]), tau_f = median[2])
}
rbind(RW1 = precisions(fit_rw1), RW2 = precisions(fit_rw2))
```

         noise_sd     tau_f
    RW1 0.1807623 3.6835618
    RW2 0.2055911 0.5928623

The RW2’s estimate of the noise’s standard deviation is close to the 0.2
of the simulation, while the rougher RW1 follows the data more closely
and leaves less to the noise. The two precisions are not comparable:
they are precisions of first and of second differences.

### The fitted curves

The posterior means and 95% credible intervals of $f$ at the values of
$x$ are the summaries of the random effect
(<a href="#fig-curves" class="quarto-xref">Figure 1</a>):

``` r
curve_of <- function(fit, model) {
    s <- fit$summary.random$x
    data.frame(model = model, x = s$ID, mean = s$mean, lower = s$"0.025quant", upper = s$"0.975quant")
}
curves <- rbind(curve_of(fit_rw1, "RW1"), curve_of(fit_rw2, "RW2"))
ggplot(curves, aes(x)) +
    geom_point(aes(x, y), data = simulated, colour = "grey60", size = 0.8) +
    geom_ribbon(aes(ymin = lower, ymax = upper), fill = "steelblue", alpha = 0.3) +
    geom_line(aes(y = mean), colour = "steelblue4") +
    geom_line(aes(x, f), data = simulated, linetype = "dashed") +
    facet_wrap(~ model) +
    labs(x = "x", y = "f(x)") +
    theme_minimal()
```

<div id="fig-curves">

![](27_random_walk_smoothing_files/figure-commonmark/fig-curves-1.svg)

Figure 1: Posterior means (lines) and pointwise 95% credible intervals
(bands) of the curve under the RW1 and RW2 priors, with the true curve
(dashed) and the data (points).

</div>

Both posterior means follow the true curve. The RW1’s is rough, with
small steps where the curve is flat, as its prior favours constant
pieces; the RW2’s, whose prior favours straight lines, is smooth, but it
does not reach the bottom of the last trough, where the curve bends
fastest. The bands are pointwise: each covers $f$ at one value with 95%
posterior probability, which is not the probability that the whole curve
lies within them.

## The prior on smoothness and `scale.model`

The precision of a random walk is a precision of its increments, so its
meaning depends on the spacing of the values: an RW2’s second
differences over a spacing $h$ have variance proportional to $h^3$, so
measuring $x$ in units ten times as large divides the precision that
fits the data by 1000. Without scaling, the default gamma prior on
$\tau_f$ and R-INLA’s starting value for it, $\log \tau_f = 4$, then
mean different things in different units. Refitting the RW2 without
`scale.model`, with $x$ as it is and divided by 10 as in Wang et al.
(2018):

``` r
simulated$x10 <- simulated$x / 10
fit_unscaled <- inla(y ~ -1 + f(x, model = "rw2", constr = FALSE), data = simulated)
fit_unscaled_x10 <- inla(y ~ -1 + f(x10, model = "rw2", constr = FALSE), data = simulated)
fit_scaled_x10 <- inla(y ~ -1 + f(x10, model = "rw2", constr = FALSE, scale.model = TRUE), data = simulated)
rbind("x, unscaled" = precisions(fit_unscaled), "x / 10, unscaled" = precisions(fit_unscaled_x10),
      "x, scaled" = precisions(fit_rw2), "x / 10, scaled" = precisions(fit_scaled_x10))
```

                      noise_sd        tau_f
    x, unscaled      0.2055700 1.046619e-03
    x / 10, unscaled 0.4839003 1.861391e+04
    x, scaled        0.2055911 5.928623e-01
    x / 10, scaled   0.2055910 5.933016e-01

With $x$ as it is, the unscaled fit gives the same curve as the scaled
one. Divided by 10, the precision that fits the data is about $10^{-6}$,
far below the starting value $e^4$, and the optimiser stops at another,
local mode of the posterior of the hyperparameters, where the curve is
nearly a straight line, its precision is large and the noise takes the
rest. Started near $10^{-6}$, it finds the fit, with a far larger
marginal likelihood:

``` r
fit_unscaled_x10_start <- inla(y ~ -1 + f(x10, model = "rw2", constr = FALSE,
                                          hyper = list(prec = list(initial = log(1e-6)))), data = simulated)
rbind("start at exp(4)" = c(precisions(fit_unscaled_x10), mlik = unname(fit_unscaled_x10$mlik[1, 1])),
      "start at 1e-6" = c(precisions(fit_unscaled_x10_start), mlik = unname(fit_unscaled_x10_start$mlik[1, 1])))
```

                     noise_sd        tau_f      mlik
    start at exp(4) 0.4839003 1.861391e+04 -1100.544
    start at 1e-6   0.2056073 1.047092e-06 -1059.918

The scaled random walks give the same posterior in both units, and the
default starting value suits them. Scaling also makes a prior on
$\tau_f$ interpretable: $1/\sqrt{\tau_f}$ is then a typical marginal
standard deviation of $f$ about its level, so that a penalised
complexity prior (Simpson et al. 2017) such as
`list(prior = "pc.prec", param = c(1, 0.01))`, which gives that standard
deviation a 1% chance of exceeding 1, means the same for any covariate.

## Binning and irregular locations

The LIDAR distances are irregularly spaced, and an RW2 on them has one
node per distance. The fits of this section keep R-INLA’s unscaled
random walks, as `crw2` has no scaled version; their precisions are in
the units of `range`.

``` r
fit_lidar <- inla(logratio ~ -1 + f(range, model = "rw2", constr = FALSE), data = lidar)
```

With many distinct values, binning the covariate gives a smaller latent
field. `inla.group` replaces each value by a representative of its bin,
here one of 25 bins of equal width:

``` r
lidar$binned <- inla.group(lidar$range, n = 25)
length(unique(lidar$binned))
```

    [1] 25

``` r
fit_binned <- inla(logratio ~ -1 + f(binned, model = "rw2", constr = FALSE), data = lidar)
```

The continuous RW2 has two nodes per distance, the function and its
derivative:

``` r
fit_crw2 <- inla(logratio ~ -1 + f(range, model = "crw2", constr = FALSE), data = lidar)
nrow(fit_crw2$summary.random$range)
```

    [1] 442

The values of a random walk need not all be observed. `values` gives the
values at which the walk is defined, here every whole distance from 390
to 720, so that the walk is regular and the posterior of $f$ at the
distances without a pulse comes with the fit:

``` r
fit_grid <- inla(logratio ~ -1 + f(range, model = "rw2", constr = FALSE, values = 390:720), data = lidar)
nrow(fit_grid$summary.random$range)
```

    [1] 331

The four fits give nearly the same noise and curve:

``` r
lidar_fits <- list(irregular = fit_lidar, binned = fit_binned, crw2 = fit_crw2, grid = fit_grid)
t(sapply(lidar_fits, function(fit) c(nodes = nrow(fit$summary.random[[1]]), precisions(fit))))
```

              nodes   noise_sd    tau_f
    irregular   221 0.07938486 161008.9
    binned       25 0.08060367 169950.0
    crw2        442 0.07940610 160671.9
    grid        331 0.07939883 160784.7

The 25 bins give nearly the same noise as the 221 distances, with a
latent field a ninth of the size, and the continuous RW2 and the regular
grid give the same fit as the RW2 on the distances. The precisions of
these unscaled walks are large because they are per unit of `range`,
over which the curve changes little.

### Credible bands

<a href="#fig-lidar" class="quarto-xref">Figure 2</a> shows the
posterior mean and the pointwise 95% credible intervals of $f$ on the
grid:

``` r
grid <- fit_grid$summary.random$range
ggplot(grid, aes(ID)) +
    geom_ribbon(aes(ymin = `0.025quant`, ymax = `0.975quant`), fill = "steelblue", alpha = 0.3) +
    geom_line(aes(y = mean), colour = "steelblue4") +
    geom_point(aes(range, logratio), data = lidar, size = 0.8) +
    labs(x = "range", y = "log ratio") +
    theme_minimal()
```

<div id="fig-lidar">

![](27_random_walk_smoothing_files/figure-commonmark/fig-lidar-1.svg)

Figure 2: The LIDAR data (points), with the posterior mean (line) and
pointwise 95% credible intervals (band) of an RW2 on a grid of every
whole distance.

</div>

The log ratio is flat up to a range of about 550 and then falls steeply.
The band widens only at the ends, where there are data on one side only.
The data, however, are far noisier at long ranges than at short ones,
which a single noise variance does not describe: the curve is well
estimated, but the spread of new observations would be overstated at
short ranges and understated at long ones.

## Regression splines and P-splines

A **regression spline** writes $f$ as a combination of a few basis
functions, such as cubic B-splines, whose coefficients are fixed
effects. As Gómez-Rubio (2020, sec. 9.2), we place knots every 10 units
from 400 to 700, which gives 35 cubic B-splines on the range of the
data, which `splineDesign` evaluates by de Boor’s recurrence (de Boor
1978). The model observes the coefficients $\boldsymbol\beta$ through
the matrix $B$ of the B-splines at the data, $\boldsymbol\eta = B
\boldsymbol\beta$, which is R-INLA’s predictor matrix `A`; an `iid`
effect with its precision fixed at 0.001 gives the coefficients the
vague $N(0, 1000)$ prior of fixed effects.

``` r
knots <- c(rep(390, 4), seq(400, 700, by = 10), rep(720, 4))
B <- splineDesign(knots, lidar$range, ord = 4)
dim(B)
```

    [1] 221  35

``` r
spline_data <- list(logratio = lidar$logratio, k = 1:ncol(B))
fixed <- list(prec = list(initial = log(0.001), fixed = TRUE))
fit_bspline <- inla(logratio ~ -1 + f(k, model = "iid", hyper = fixed), data = spline_data,
                    control.predictor = list(A = B, compute = TRUE))
```

With so many knots the curve follows the noise. A **P-spline** (Eilers
and Marx 1996) keeps the knots and penalises the differences of
neighbouring coefficients instead; in a Bayesian P-spline the penalty is
an RW2 prior on the coefficients (Lang and Brezger 2004):

``` r
fit_pspline <- inla(logratio ~ -1 + f(k, model = "rw2", constr = FALSE), data = spline_data,
                    control.predictor = list(A = B, compute = TRUE))
fit_pspline$summary.hyperpar[, 1:5]
```

                                                 mean         sd 0.025quant
    Precision for the Gaussian observations  159.9804   15.58372   131.2303
    Precision for k                         4194.8405 2314.28669  1277.1710
                                             0.5quant 0.975quant
    Precision for the Gaussian observations  159.3192   192.5243
    Precision for k                         3686.0299 10086.4537

mgcv fits a penalised regression spline too, with its smoothing
parameter estimated by restricted maximum likelihood (Wood 2017):

``` r
fit_gam <- mgcv::gam(logratio ~ s(range, k = 20), data = lidar, method = "REML")
```

<a href="#fig-splines" class="quarto-xref">Figure 3</a> compares the
curves at the data:

``` r
fits <- rbind(data.frame(model = "regression spline", range = lidar$range,
                         mean = fit_bspline$summary.fitted.values$mean[1:nrow(lidar)]),
              data.frame(model = "P-spline", range = lidar$range,
                         mean = fit_pspline$summary.fitted.values$mean[1:nrow(lidar)]),
              data.frame(model = "RW2", range = grid$ID, mean = grid$mean),
              data.frame(model = "mgcv", range = lidar$range, mean = unname(fitted(fit_gam))))
ggplot(fits, aes(range, mean, colour = model)) +
    geom_point(aes(range, logratio), data = lidar, colour = "grey60", size = 0.8) +
    geom_line() +
    scale_colour_viridis_d(end = 0.9) +
    labs(x = "range", y = "log ratio", colour = NULL) +
    theme_minimal()
```

<div id="fig-splines">

![](27_random_walk_smoothing_files/figure-commonmark/fig-splines-1.svg)

Figure 3: The LIDAR data (points) with the posterior means of a
regression spline with 35 B-splines, of a P-spline and of the RW2 on the
grid, and mgcv’s penalised regression spline.

</div>

The regression spline, with 35 free coefficients, wiggles where the data
are noisy. The P-spline, the RW2 on the grid and mgcv’s spline are hard
to tell apart: penalising roughness, by a prior or by a penalty, lets
the data choose how smooth the curve is, and the choice of knots matters
little once there are enough of them.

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
official_fits <- list(rw1 = fit_rw1, rw2 = fit_rw2, unscaled = fit_unscaled, unscaled_x10 = fit_unscaled_x10,
                      unscaled_x10_start = fit_unscaled_x10_start, scaled_x10 = fit_scaled_x10, lidar = fit_lidar, binned = fit_binned, crw2 = fit_crw2,
                      grid = fit_grid, bspline = fit_bspline, pspline = fit_pspline)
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
forked <- with_rinla_fork(function(simulated, lidar, spline_data, B) {
    rw <- function(formula, data) inla(formula, data = data)
    fixed <- list(prec = list(initial = log(0.001), fixed = TRUE))
    fits <- list(
        rw1 = rw(y ~ -1 + f(x, model = "rw1", constr = FALSE, scale.model = TRUE), simulated),
        rw2 = rw(y ~ -1 + f(x, model = "rw2", constr = FALSE, scale.model = TRUE), simulated),
        unscaled = rw(y ~ -1 + f(x, model = "rw2", constr = FALSE), simulated),
        unscaled_x10 = rw(y ~ -1 + f(x10, model = "rw2", constr = FALSE), simulated),
        unscaled_x10_start = rw(y ~ -1 + f(x10, model = "rw2", constr = FALSE,
                                           hyper = list(prec = list(initial = log(1e-6)))), simulated),
        scaled_x10 = rw(y ~ -1 + f(x10, model = "rw2", constr = FALSE, scale.model = TRUE), simulated),
        lidar = rw(logratio ~ -1 + f(range, model = "rw2", constr = FALSE), lidar),
        binned = rw(logratio ~ -1 + f(binned, model = "rw2", constr = FALSE), lidar),
        crw2 = rw(logratio ~ -1 + f(range, model = "crw2", constr = FALSE), lidar),
        grid = rw(logratio ~ -1 + f(range, model = "rw2", constr = FALSE, values = 390:720), lidar),
        bspline = inla(logratio ~ -1 + f(k, model = "iid", hyper = fixed), data = spline_data,
                       control.predictor = list(A = B, compute = TRUE)),
        pspline = inla(logratio ~ -1 + f(k, model = "rw2", constr = FALSE), data = spline_data,
                       control.predictor = list(A = B, compute = TRUE)))
    list(fits = fits, build = rinla_build())
}, simulated = simulated, lidar = lidar, spline_data = spline_data, B = B)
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
deviations of the hyperparameters and of the curves (the random
effects), in units of the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) {
    if (is.null(b) || nrow(b) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar),
      "curve (sd)" = largest(a$summary.random[[1]], b$summary.random[[1]]))
})
knitr::kable(t(ifelse(is.na(differences), "—", ifelse(differences == 0, "0", sprintf("%.1e", differences)))),
             align = "r")
```

|                    | log marginal likelihood | hyperparameters (sd) | curve (sd) |
|:-------------------|------------------------:|---------------------:|-----------:|
| rw1                |                -1.3e-07 |              8.1e-07 |    2.0e-07 |
| rw2                |                -1.1e-07 |              1.8e-06 |    3.8e-07 |
| unscaled           |                -3.1e-07 |              1.6e-06 |    2.4e-06 |
| unscaled_x10       |                 7.8e-03 |              1.4e-01 |    1.4e-02 |
| unscaled_x10_start |                -7.3e-09 |              5.5e-06 |    3.0e-06 |
| scaled_x10         |                -1.5e-07 |              4.7e-07 |    9.7e-07 |
| lidar              |                -4.5e-07 |              3.6e-06 |    8.2e-07 |
| binned             |                 9.0e-09 |              7.7e-07 |    2.6e-07 |
| crw2               |                -1.2e-08 |              1.0e-07 |    3.3e-08 |
| grid               |                 1.2e-07 |              5.2e-07 |    4.3e-08 |
| bspline            |                -2.3e-07 |              1.1e-08 |    1.5e-08 |
| pspline            |                -2.0e-06 |              2.8e-05 |    1.3e-05 |

The differences are small, at most $3 \times 10^{-5}$ posterior standard
deviations, except in the unscaled RW2 of $x/10$ started at
$\log \tau_f = 4$. Refits with the official program plus one fix show
that the fix of the log posterior of the hyperparameters for
all-Gaussian data, which R-INLA took from an expansion of the likelihood
whose terms cancel ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
accounts for nearly all the small ones, and the fix of the skewness
correction of the hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
for the rest. The fit of $x/10$, which stops at the local mode, depends
on how R-INLA searches for the mode where its optimiser stalls: its
“stupid search” steps away from the current point with a step that
should grow at each attempt, but in the official build grows only once
([R-INLA bug
111](https://github.com/ecorecipes/r-inla/tree/fix/111-stupid-search-counter)).
With that fix alone, the official program comes within
$3 \times 10^{-4}$ posterior standard deviations of the forked build
without the fix of bug 131, and within $1.4 \times 10^{-3}$ in the log
marginal likelihood; that fix, which changes the last digits of the
posterior of the hyperparameters, moves where the search stops by 0.39
posterior standard deviations.

## Summary

In this vignette we:

1.  Smoothed a simulated curve with scaled RW1 and RW2 priors, without
    an intercept and with `constr = FALSE`, and drew the posterior means
    and pointwise credible intervals of the curves.
2.  Saw that the meaning of an unscaled random walk’s precision, and so
    of its prior and starting value, depends on the units of the
    covariate, and that `scale.model = TRUE` removes the dependence.
3.  Smoothed the LIDAR data with an RW2 on irregularly spaced values, on
    a binned covariate (`inla.group`), with the continuous RW2 (`crw2`)
    and on a regular grid of `values` that includes unobserved points.
4.  Compared the random walks with a regression spline on cubic
    B-splines, a Bayesian P-spline and mgcv’s penalised regression
    spline.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-deboor1978practical" class="csl-entry">

Boor, Carl de. 1978. *A Practical Guide to Splines*. Applied
Mathematical Sciences. Springer New York.
<https://doi.org/10.1007/978-1-4612-6333-3>.

</div>

<div id="ref-eilers1996flexible" class="csl-entry">

Eilers, Paul H. C., and Brian D. Marx. 1996. “Flexible Smoothing with
B-Splines and Penalties.” *Statistical Science* 11 (2): 89–121.
<https://doi.org/10.1214/ss/1038425655>.

</div>

<div id="ref-fahrmeir2001bayesian" class="csl-entry">

Fahrmeir, Ludwig, and Stefan Lang. 2001. “Bayesian Inference for
Generalized Additive Mixed Models Based on Markov Random Field Priors.”
*Journal of the Royal Statistical Society Series C: Applied Statistics*
50 (2): 201–20. <https://doi.org/10.1111/1467-9876.00229>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-harezlak2018semiparametric" class="csl-entry">

Harezlak, Jaroslaw, David Ruppert, and Matt P. Wand. 2018.
*Semiparametric Regression with R*. Springer New York.
<https://doi.org/10.1007/978-1-4939-8853-2>.

</div>

<div id="ref-holst1996locally" class="csl-entry">

Holst, Ulla, Ola Hössjer, Claes Björklund, Pär Ragnarson, and Hans
Edner. 1996. “Locally Weighted Least Squares Kernel Regression and
Statistical Evaluation of LIDAR Measurements.” *Environmetrics* 7 (4):
401–16.
[https://doi.org/10.1002/(SICI)1099-095X(199607)7:4\<401::AID-ENV221\>3.0.CO;2-D](https://doi.org/10.1002/(SICI)1099-095X(199607)7:4<401::AID-ENV221>3.0.CO;2-D).

</div>

<div id="ref-lang2004bayesian" class="csl-entry">

Lang, Stefan, and Andreas Brezger. 2004. “Bayesian P-Splines.” *Journal
of Computational and Graphical Statistics* 13 (1): 183–212.
<https://doi.org/10.1198/1061860043010>.

</div>

<div id="ref-lindgren2008second" class="csl-entry">

Lindgren, Finn, and Håvard Rue. 2008. “On the Second-Order Random Walk
Model for Irregular Locations.” *Scandinavian Journal of Statistics* 35
(4): 691–700. <https://doi.org/10.1111/j.1467-9469.2008.00610.x>.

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

<div id="ref-rue2005gaussian" class="csl-entry">

Rue, Havard, and Leonhard Held. 2005. *Gaussian Markov Random Fields*.
Chapman & Hall/CRC. <https://doi.org/10.1201/9780203492024>.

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

<div id="ref-ruppert2003semiparametric" class="csl-entry">

Ruppert, David, M. P. Wand, and R. J. Carroll. 2003. *Semiparametric
Regression*. Cambridge University Press.
<https://doi.org/10.1017/CBO9780511755453>.

</div>

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-sorbye2014scaling" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2014. “Scaling Intrinsic
Gaussian Markov Random Field Priors in Spatial Modelling.” *Spatial
Statistics* 8: 39–51. <https://doi.org/10.1016/j.spasta.2013.06.004>.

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

<div id="ref-wood2017generalized" class="csl-entry">

Wood, Simon N. 2017. *Generalized Additive Models: An Introduction with
R*. 2nd ed. Chapman & Hall/CRC. <https://doi.org/10.1201/9781315370279>.

</div>

</div>
