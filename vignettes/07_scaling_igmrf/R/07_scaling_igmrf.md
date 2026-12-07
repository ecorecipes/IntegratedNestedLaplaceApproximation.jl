# Scaling intrinsic GMRFs and their priors, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The generalised variance](#the-generalised-variance)
  - [What a prior on the precision
    means](#what-a-prior-on-the-precision-means)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The estimated functions](#the-estimated-functions)
  - [The standard deviation of the random
    walk](#the-standard-deviation-of-the-random-walk)
- [Several random effects](#several-random-effects)
  - [Sensitivity to the prior](#sensitivity-to-the-prior)
  - [Penalised complexity priors](#penalised-complexity-priors)
- [A user’s structure matrix](#a-users-structure-matrix)
- [Disconnected graphs](#disconnected-graphs)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Random walks of first and second order and the Besag model of areal data
are **intrinsic Gaussian Markov random fields** (IGMRFs) (Rue and Held
2005). Their density is improper,

$$\pi(\mathbf{x} \mid \tau) \propto \tau^{(n-k)/2} \exp\left(-\frac{\tau}{2}\, \mathbf{x}^\top \mathbf{R}\, \mathbf{x}\right),$$

where the structure matrix $\mathbf{R}$, of rank $n-k$, encodes the
neighbourhood of the model, and $\tau$ is a precision. A random walk of
first order penalises deviations from a constant, one of second order
deviations from a line. Under constraints that remove the null space of
$\mathbf{R}$ (a sum to zero, and no linear trend for the second order),
the marginal variances are $\sigma^2(x_i) = (\mathbf{R}^{-})_{ii}/\tau$,
where $\mathbf{R}^-$ is a generalised inverse. They depend on the model,
its graph and, for a random walk, the spacing of its positions, so that
a prior on $\tau$ means something different for each. The **generalised
variance** is their geometric mean at $\tau = 1$,

$$\sigma^2_{\mathrm{GV}} = \exp\left\{\frac{1}{n} \sum_{i=1}^n \log (\mathbf{R}^{-})_{ii}\right\},$$

and **scaling** a model replaces $\mathbf{R}$ by
$\sigma^2_{\mathrm{GV}}\, \mathbf{R}$, whose generalised variance is 1
(Sørbye and Rue 2014). Then $1/\sqrt{\tau}$ is the typical marginal
standard deviation of every scaled model, and the same prior on $\tau$
means the same for all of them.

| Term | Meaning |
|:---|:---|
| $\mathbf{R}$ | the structure matrix of an IGMRF, of rank $n - k$ |
| $\tau$ | the precision |
| $\sigma^2(x_i)$ | the marginal variance of $x_i$, under the constraints |
| $\sigma^2_{\mathrm{GV}}$ | the generalised variance, the geometric mean of the $\sigma^2(x_i)$ at $\tau = 1$ |
| $U$, $\alpha$ | an upper limit of the typical marginal standard deviation, exceeded with prior probability $\alpha$ |

The vignette follows R-INLA’s vignette “Scaling IGMRF-models in R-INLA”
(Sørbye 2023), on a simulated function and on the rents of flats in
Munich (Rue and Held 2005; Fahrmeir et al. 2013), with Gómez-Rubio
(2020, sec. 3.5.4, §5.6). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al.
2017, 2026; van Niekerk et al. 2023) and R (R Core Team 2026), with
figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../07_scaling_igmrf.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(Matrix)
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

The first data set is simulated, as in Sørbye (2023): the function
$f(x) = x/101 + \sin(2\pi x/101) - 0.5$ at $x = 0, 1, \ldots, 100$,
observed with Gaussian noise of standard deviation 0.5. The vignettes’
`generate_data.jl` writes it, with a fixed seed:

``` r
smooth <- read.csv("../smooth.csv")
head(smooth, 3)
```

      x         f       y
    1 0 -0.500000 -1.6700
    2 1 -0.427929 -0.9093
    3 2 -0.356099 -0.2311

The second has the rents, in euros per square metre, of 2035 flats in
Munich in 1999, with the flats’ floor space (`floor_size`, square
metres), year of construction (`year`), district (`location`, one of
380), indicators of a good and of the best residential areas
(`Gute_Wohnlage`, `Beste_Wohnlage`), of no hot water (`Keine_Wwv`), no
central heating (`Keine_Zh`), no tiles in the bathroom (`Kein_Badkach`),
a special bathroom (`Besond_Bad`) and an upmarket kitchen
(`Gehobene_Kueche`), and of the number of rooms (`zim1` to `zim6`) (Rue
and Held 2005, sec. 4.2.2; Fahrmeir et al. 2013). R-INLA distributes the
data as `Munich`, with the neighbours of the districts in
`demodata/munich.graph`. The vignettes’ `export_data.R` exports both,
with underscores for the dots of R-INLA’s names, so that both languages
use the same names:

``` r
munich <- read.csv("../munich.csv")
munich_graph <- read.csv("../munich_graph.csv")
c(flats = nrow(munich), districts = 380, neighbouring_pairs = nrow(munich_graph))
```

                 flats          districts neighbouring_pairs 
                  2035                380                867 

## The generalised variance

A random walk at positions $s_1 < \cdots < s_n$, with spacings
$\delta_k = s_{k+1} - s_k$, has the structure matrix
$\mathbf{R} = \sum_k \delta_k^{-1} \mathbf{d}_k \mathbf{d}_k^\top$ with
$\mathbf{d}_k = \mathbf{e}_{k+1} - \mathbf{e}_k$ (first order), or
$\mathbf{R} = \sum_k 2(\delta_{k-1} + \delta_k)^{-1} \mathbf{d}_k \mathbf{d}_k^\top$
with
$\mathbf{d}_k = \mathbf{e}_{k-1}/\delta_{k-1} - (1/\delta_{k-1} + 1/\delta_k)\mathbf{e}_k + \mathbf{e}_{k+1}/\delta_k$
(second order), where $\mathbf{e}_k$ is the $k$th unit vector (Lindgren
and Rue 2008):

``` r
rw1_structure <- function(s) {
    D <- diff(diag(length(s)))
    t(D) %*% diag(1 / diff(s)) %*% D
}
rw2_structure <- function(s) {
    n <- length(s)
    d <- diff(s)
    D <- matrix(0, n - 2, n)
    for (k in 2:(n - 1)) D[k - 1, (k - 1):(k + 1)] <- c(1 / d[k - 1], -(1 / d[k - 1] + 1 / d[k]), 1 / d[k])
    t(D) %*% diag(2 / (d[-(n - 1)] + d[-1])) %*% D
}
```

`inla.scale.model` scales a structure matrix, given constraints that
remove its null space, and `inla.scale.model.internal` returns the
marginal variances of the scaled model too. As the scaled matrix is
$\sigma^2_{\mathrm{GV}}\mathbf{R}$, the ratio of any of its entries to
$\mathbf{R}$’s is the generalised variance:

``` r
generalised_variance <- function(R, A) {
    scaled <- inla.scale.model.internal(R, constr = list(A = A, e = rep(0, nrow(A))))
    gv <- scaled$Q[1, 1] / R[1, 1]
    list(gv = gv, sd = sqrt(scaled$var * gv))
}
s <- 1:100
rw1 <- generalised_variance(rw1_structure(s), matrix(1, 1, 100))
rw2 <- generalised_variance(rw2_structure(s), rbind(1, s))
c(rw1 = rw1$gv, rw2 = rw2$gv)
```

          rw1       rw2 
      15.1145 1691.2518 

At $\tau = 1$ the typical variance of a random walk of second order on
100 nodes is over a hundred times that of one of first order, and both
vary along the walk:

``` r
sds <- data.frame(node = rep(s, 2), sd = c(rw1$sd, rw2$sd),
                  model = rep(c("first order", "second order"), each = 100))
ggplot(sds, aes(node, sd)) +
    geom_point(size = 0.8) +
    facet_wrap(~ model, scales = "free_y") +
    labs(x = "node", y = "marginal standard deviation") +
    theme_minimal()
```

<div id="fig-marginal-sd">

![](07_scaling_igmrf_files/figure-commonmark/fig-marginal-sd-1.svg)

Figure 1: Marginal standard deviations of random walks of first and
second order on 100 nodes, at precision 1.

</div>

A random walk of second order with spacing $h$ has the structure matrix
$\mathbf{R}/h^3$, so that its generalised variance is $h^3$ times that
at unit spacing.

### What a prior on the precision means

Through the generalised variance, a prior on $\tau$ is a prior on the
typical marginal standard deviation, $\sigma_{\mathrm{GV}}/\sqrt{\tau}$
(Sørbye and Rue 2014). An upper limit $U$ that it exceeds with a small
probability $\alpha$,
$P(\sigma_{\mathrm{GV}}/\sqrt{\tau} > U) = \alpha$, summarises the
prior. For R-INLA’s default, a gamma prior on $\tau$ with shape $a = 1$
and rate $b = 5 \times 10^{-5}$, $b\tau$ is gamma with shape $a$ and
rate 1, so that
$U = \sigma_{\mathrm{GV}} \sqrt{b / F^{-1}(\alpha; a, 1)}$, where
$F^{-1}$ is the gamma quantile function. With $\alpha = 0.001$, for a
scaled model ($\sigma_{\mathrm{GV}} = 1$) and for unscaled random walks
of second order on the 101 points of the simulated data, at spacings
0.01, 1 and 10:

``` r
upper_limit <- function(gv, a = 1, b = 5e-5, alpha = 0.001) sqrt(gv * b / qgamma(alpha, a, 1))
spacings <- c(0.01, 1, 10)
gv_smooth <- sapply(spacings, function(h) {
    generalised_variance(rw2_structure(smooth$x * h), rbind(1, smooth$x * h))$gv
})
data.frame(model = c("scaled", paste("unscaled, spacing", spacings)), U = upper_limit(c(1, gv_smooth)))
```

                       model            U
    1                 scaled 2.235509e-01
    2 unscaled, spacing 0.01 9.329275e-03
    3    unscaled, spacing 1 9.329275e+00
    4   unscaled, spacing 10 2.950176e+02

The same prior allows the scaled model a typical deviation from a line
of about 0.22, and the unscaled one anything from about 0.01 to 300,
depending only on the units of $x$.

## The model

The simulated observations are Gaussian, around an intercept plus a
random walk of second order in $x$,

$$y_i = \beta_0 + f(x_i) + \varepsilon_i, \qquad \varepsilon_i \sim N(0, \tau_\varepsilon^{-1}),$$

with R-INLA’s default priors, among them the gamma prior above on the
precision $\tau$ of $f$. The covariate is measured in three units, as
$x$ times 0.01, 1 or 10, and $f$ is scaled (`scale.model = TRUE`) or not
(Sørbye 2023).

## Fitting the model

``` r
smooth_fits <- list()
for (h in spacings) {
    data <- data.frame(y = smooth$y, x = smooth$x * h)
    for (scaled in c(TRUE, FALSE)) {
        name <- paste0(if (scaled) "scaled_" else "unscaled_", h)
        smooth_fits[[name]] <- inla(y ~ 1 + f(x, model = "rw2", scale.model = scaled), family = "gaussian",
                                    data = data)
    }
}
names(smooth_fits)
```

    [1] "scaled_0.01"   "unscaled_0.01" "scaled_1"      "unscaled_1"   
    [5] "scaled_10"     "unscaled_10"  

## Results

### The estimated functions

``` r
curves <- do.call(rbind, lapply(spacings, function(h) {
    data.frame(x = smooth$x, y = smooth$y, truth = smooth$f, spacing = paste("spacing", h),
               scaled = smooth_fits[[paste0("scaled_", h)]]$summary.fitted.values$mean,
               unscaled = smooth_fits[[paste0("unscaled_", h)]]$summary.fitted.values$mean)
}))
curves$spacing <- factor(curves$spacing, levels = paste("spacing", spacings))
ggplot(curves, aes(x)) +
    geom_point(aes(y = y), size = 0.5, colour = "grey60") +
    geom_line(aes(y = truth), colour = "grey50", linewidth = 1) +
    geom_line(aes(y = scaled)) +
    geom_line(aes(y = unscaled), linetype = "dashed") +
    facet_wrap(~ spacing) +
    labs(x = "x", y = "f(x)") +
    theme_minimal()
```

<div id="fig-smooth">

![](07_scaling_igmrf_files/figure-commonmark/fig-smooth-1.svg)

Figure 2: The data (points), the true function (grey), and the posterior
means of the scaled (solid) and unscaled (dashed) random walks, with the
covariate in three units.

</div>

With the scaled model the estimate is the same in every unit. Unscaled,
the same prior allows hardly any deviation from a line when the spacing
is 0.01, and the estimate is a straight line; at spacing 10 it allows
much more, and the estimate follows the noise more closely. The root
mean squared errors of the estimates are 0.11 for the scaled model in
every unit, and 0.45, 0.11 and 0.16 for the unscaled one:

``` r
sapply(smooth_fits, function(fit) sqrt(mean((fit$summary.fitted.values$mean - smooth$f)^2)))
```

      scaled_0.01 unscaled_0.01      scaled_1    unscaled_1     scaled_10 
        0.1108124     0.4454975     0.1108125     0.1132412     0.1108128 
      unscaled_10 
        0.1570828 

### The standard deviation of the random walk

The posterior of the scaled model’s typical marginal standard deviation,
$1/\sqrt{\tau}$, is the same in every unit; that of the unscaled model’s
$1/\sqrt{\tau}$ is not, as its meaning changes with the spacing:

``` r
sd_summary <- function(fit, term) {
    m <- inla.tmarginal(function(t) 1 / sqrt(t), fit$marginals.hyperpar[[paste("Precision for", term)]])
    c(mean = inla.emarginal(identity, m), inla.qmarginal(c(0.025, 0.975), m))
}
t(sapply(smooth_fits, sd_summary, term = "x"))
```

                         mean                        
    scaled_0.01   0.585507069 0.332085682 0.980032185
    unscaled_0.01 0.009884518 0.003406272 0.025873734
    scaled_1      0.585489659 0.332074275 0.980003813
    unscaled_1    0.014532174 0.008354642 0.024116676
    scaled_10     0.585488726 0.332072176 0.979997673
    unscaled_10   0.002751369 0.001958930 0.003817192

## Several random effects

The rents of the flats in Munich depend on several effects modelled by
IGMRFs: a Besag model of the district, and random walks of second order
in the year of construction and in the floor space, with fixed effects
of the other covariates (Rue and Held 2005, sec. 4.2.2; Sørbye 2023):

$$\text{rent}_i = f_1(\text{location}_i) + f_2(\text{year}_i) + f_3(\text{floor\_size}_i) + \mathbf{z}_i^\top\boldsymbol\beta + \varepsilon_i.$$

The rooms’ indicators take the place of an intercept. The fixed effects
have normal priors of precision 1, and the three precisions the same
gamma prior, of shape 1 and rate 0.01, as in the original analyses. The
year’s effect is defined on every year from 1918 to 2001 (`values`), not
only on those in the data:

``` r
graph <- system.file("demodata/munich.graph", package = "INLA")
covariates <- paste("Gute_Wohnlage + Beste_Wohnlage + Keine_Wwv + Keine_Zh + Kein_Badkach + Besond_Bad",
                    "+ Gehobene_Kueche + zim1 + zim2 + zim3 + zim4 + zim5 + zim6")
munich_formula <- function(hyper, scaled) {
    as.formula(paste("rent ~ -1",
                     "+ f(location, model = 'besag', graph = graph, initial = 1, hyper = hyper, scale.model = scaled)",
                     "+ f(year, model = 'rw2', values = 1918:2001, hyper = hyper, scale.model = scaled)",
                     "+ f(floor_size, model = 'rw2', hyper = hyper, scale.model = scaled) +", covariates))
}
gamma_prior <- function(b) list(prec = list(prior = "loggamma", param = c(1, b)))
fit_munich <- function(hyper, scaled) {
    inla(munich_formula(hyper, scaled), data = munich, control.fixed = list(prec = 1))
}
munich_unscaled <- fit_munich(gamma_prior(0.01), FALSE)
munich_scaled <- fit_munich(gamma_prior(0.01), TRUE)
munich_scaled$summary.hyperpar
```

                                                 mean         sd 0.025quant
    Precision for the Gaussian observations 0.2671198 0.00902912 0.24969461
    Precision for location                  3.9345878 1.53643093 1.82904554
    Precision for year                      1.3245881 0.89941735 0.30367908
    Precision for floor_size                0.4574529 0.34723785 0.09488875
                                             0.5quant 0.975quant      mode
    Precision for the Gaussian observations 0.2669983  0.2852408 0.2668229
    Precision for location                  3.6415083  7.7715294 3.1171383
    Precision for year                      1.0997263  3.6677878 0.7381711
    Precision for floor_size                0.3645907  1.3740420 0.2299684

Unscaled, the three effects have very different generalised variances,
so that one prior implies very different upper limits $U$ of their
typical standard deviations. The Besag model’s structure matrix is
$\mathbf{D} - \mathbf{W}$, with $\mathbf{W}$ the adjacency matrix of the
districts and $\mathbf{D}$ the diagonal matrix of their numbers of
neighbours:

``` r
W <- sparseMatrix(i = c(munich_graph$i, munich_graph$j), j = c(munich_graph$j, munich_graph$i), x = 1,
                  dims = c(380, 380))
R_location <- Diagonal(x = rowSums(W)) - W
years <- 1918:2001
floor_sizes <- sort(unique(munich$floor_size))
gv_munich <- c(location = generalised_variance(R_location, matrix(1, 1, 380))$gv,
               year = generalised_variance(rw2_structure(years), rbind(1, years))$gv,
               floor_size = generalised_variance(rw2_structure(floor_sizes), rbind(1, floor_sizes))$gv)
data.frame(generalised_variance = gv_munich, U_unscaled = upper_limit(gv_munich, b = 0.01),
           U_scaled = upper_limit(1, b = 0.01))
```

               generalised_variance U_unscaled U_scaled
    location              0.7509046   2.739579 3.161487
    year               1009.1109163 100.429392 3.161487
    floor_size         6336.2216485 251.655578 3.161487

Scaled, the prior allows each effect a typical standard deviation of up
to about 3.2 euros per square metre (exceeded with probability 0.001).
Unscaled, it allows the Besag model about 2.7, but the random walks of
the year and of the floor space about 100 and over 250, as their
generalised variances are about 1000 and over 6000. The estimated
effects of the year and of the floor space are smoother when the models
are scaled:

``` r
effects <- function(fit, label) {
    panels <- c("year of construction", "floor space (square metres)")
    rbind(data.frame(covariate = factor(panels[1], panels), x = fit$summary.random$year$ID,
                     effect = fit$summary.random$year$mean, model = label),
          data.frame(covariate = factor(panels[2], panels), x = fit$summary.random$floor_size$ID,
                     effect = fit$summary.random$floor_size$mean, model = label))
}
ggplot(rbind(effects(munich_scaled, "scaled"), effects(munich_unscaled, "unscaled")),
       aes(x, effect, linetype = model)) +
    geom_line() +
    facet_wrap(~ covariate, scales = "free_x") +
    labs(x = NULL, y = "effect (euros per square metre)", linetype = NULL) +
    theme_minimal()
```

<div id="fig-munich">

![](07_scaling_igmrf_files/figure-commonmark/fig-munich-1.svg)

Figure 3: Posterior means of the effects of the year of construction and
of the floor space on the rent, with scaled (solid) and unscaled
(dashed) models.

</div>

### Sensitivity to the prior

With scaled models one sensitivity analysis covers all three effects:
keep the shape $a = 1$, and choose the rate
$b = U^2 F^{-1}(0.001; 1, 1)$ that gives each upper limit $U$, from
0.001 to 30 (Sørbye 2023):

``` r
limits <- c(0.001, 0.1, 10, 30)
sensitivity <- lapply(limits, function(U) fit_munich(gamma_prior(U^2 * qgamma(0.001, 1, 1)), TRUE))
names(sensitivity) <- paste0("U_", limits)
t(sapply(sensitivity, function(fit) setNames(fit$summary.hyperpar$mean, rownames(fit$summary.hyperpar))))
```

            Precision for the Gaussian observations Precision for location
    U_0.001                               0.2670646               3.968630
    U_0.1                                 0.2670758               3.954517
    U_10                                  0.2672730               3.740108
    U_30                                  0.2687221               2.818464
            Precision for year Precision for floor_size
    U_0.001          1.3413275                0.4580587
    U_0.1            1.3203029                0.4530600
    U_10             1.2780351                0.4614207
    U_30             0.9215071                0.3831355

``` r
curves <- do.call(rbind, lapply(seq_along(limits), function(k) effects(sensitivity[[k]], paste("U =", limits[k]))))
curves$model <- factor(curves$model, levels = paste("U =", limits))
ggplot(curves, aes(x, effect, colour = model)) +
    geom_line() +
    facet_wrap(~ covariate, scales = "free_x") +
    scale_colour_viridis_d(end = 0.9) +
    labs(x = NULL, y = "effect (euros per square metre)", colour = NULL) +
    theme_minimal()
```

<div id="fig-sensitivity">

![](07_scaling_igmrf_files/figure-commonmark/fig-sensitivity-1.svg)

Figure 4: Posterior means of the effects of the year of construction and
of the floor space, with scaled models and gamma priors of upper limits
U from 0.001 to 30.

</div>

The estimates hardly change, although the upper limits range over more
than four orders of magnitude. Only at the largest, $U = 30$, do the
precisions fall, by up to about a third, which lets the effects of the
year and of the floor space bend a little more.

### Penalised complexity priors

A penalised complexity (PC) prior on a precision is defined by such a
statement directly, $P(1/\sqrt{\tau} > U) = \alpha$ (Simpson et al.
2017). For a scaled model $1/\sqrt{\tau}$ is the typical marginal
standard deviation of the effect, so that $U$ is on the scale of the
response, and means the same for the three effects. With $U = 1$ euro
per square metre and $\alpha = 0.01$:

``` r
pc_prior <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
munich_pc <- fit_munich(pc_prior, TRUE)
t(sapply(c("location", "year", "floor_size"), sd_summary, fit = munich_pc))
```

                    mean                    
    location   0.5402374 0.3743274 0.7365289
    year       0.8836847 0.5059641 1.4339441
    floor_size 1.2595370 0.7370494 2.0148793

The posterior means of the typical standard deviations are about 0.54
euros per square metre for the districts, 0.88 for the year of
construction and 1.26 for the floor space. For the floor space the data
outweigh the prior, which gave a standard deviation above 1 a
probability of only 0.01.

## A user’s structure matrix

`inla.scale.model` scales any structure matrix, for a `generic0` model
with a matrix of one’s own (`Cmatrix`). The Besag structure of the
districts, built above and scaled under a sum-to-zero constraint, gives
the same model as `besag` with `scale.model = TRUE`, up to the numerics
of the scaling:

``` r
C_location <- inla.scale.model(R_location, constr = list(A = matrix(1, 1, 380), e = 0))
generic_formula <- as.formula(paste("rent ~ -1",
    "+ f(location, model = 'generic0', Cmatrix = C_location, rankdef = 1, constr = TRUE, initial = 1,",
    "hyper = gamma_prior(0.01))",
    "+ f(year, model = 'rw2', values = 1918:2001, hyper = gamma_prior(0.01), scale.model = TRUE)",
    "+ f(floor_size, model = 'rw2', hyper = gamma_prior(0.01), scale.model = TRUE) +", covariates))
munich_generic <- inla(generic_formula, data = munich, control.fixed = list(prec = 1))
cbind(besag = munich_scaled$summary.hyperpar$mean, generic0 = munich_generic$summary.hyperpar$mean)
```

             besag  generic0
    [1,] 0.2671198 0.2671566
    [2,] 3.9345878 3.9367218
    [3,] 1.3245881 1.3253580
    [4,] 0.4574529 0.4578115

The posterior means agree to within a few thousandths of a posterior
standard deviation: the differences come from R-INLA’s numerics, which
are not the same for the two models, rather than from the models.

## Disconnected graphs

A graph of areas may fall into several connected components, such as
islands. Each component then has its own constant in the null space of
$\mathbf{D} - \mathbf{W}$, and its own generalised variance.
`inla.scale.model` scales each component separately, applying a
constraint to each component it touches, and gives an area without
neighbours unit variance (Freni-Sterrantino et al. 2018). On a small
graph of 12 areas, a chain of 5, a block of 6 and an island:

``` r
pairs <- rbind(c(1, 2), c(2, 3), c(3, 4), c(4, 5), c(6, 7), c(7, 8), c(9, 10), c(10, 11), c(6, 9), c(7, 10),
               c(8, 11))
W_small <- sparseMatrix(i = c(pairs[, 1], pairs[, 2]), j = c(pairs[, 2], pairs[, 1]), x = 1, dims = c(12, 12))
R_small <- Diagonal(x = rowSums(W_small)) - W_small
scaled_small <- inla.scale.model.internal(R_small, constr = list(A = matrix(1, 1, 12), e = 0))
component <- c(rep("chain", 5), rep("block", 6), "island")
data.frame(component, scale = diag(scaled_small$Q) / pmax(diag(R_small), 1), variance = scaled_small$var)
```

       component     scale  variance
    1      chain 0.7300372 1.6437518
    2      chain 0.7300372 0.8218759
    3      chain 0.7300372 0.5479173
    4      chain 0.7300372 0.8218759
    5      chain 0.7300372 1.6437518
    6      block 0.3814862 1.2087229
    7      block 0.3814862 0.6844575
    8      block 0.3814862 1.2087229
    9      block 0.3814862 1.2087229
    10     block 0.3814862 0.6844575
    11     block 0.3814862 1.2087229
    12    island 1.0000000 1.0000000

``` r
tapply(scaled_small$var, component, function(v) exp(mean(log(v))))
```

     block  chain island 
         1      1      1 

The chain and the block get different scale factors, so that the
geometric mean of the variances is 1 on each, and the island gets
variance 1. R-INLA’s `besag` model scales its graph in the same way with
`scale.model = TRUE`, and its `adjust.for.con.comp = TRUE`, the default,
makes `constr = TRUE` a sum-to-zero constraint on each component of more
than one area, as Freni-Sterrantino et al. (2018) recommend; the BYM2
model scales its Besag part in the same way (Riebler et al. 2016).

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
official_fits <- c(smooth_fits, list(munich_unscaled = munich_unscaled, munich_scaled = munich_scaled),
                   sensitivity, list(munich_pc = munich_pc, munich_generic = munich_generic))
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
forked <- with_rinla_fork(function(smooth, munich, C_location, covariates) {
    fits <- list()
    for (h in c(0.01, 1, 10)) {
        data <- data.frame(y = smooth$y, x = smooth$x * h)
        for (scaled in c(TRUE, FALSE)) {
            fits[[paste0(if (scaled) "scaled_" else "unscaled_", h)]] <-
                inla(y ~ 1 + f(x, model = "rw2", scale.model = scaled), family = "gaussian", data = data)
        }
    }
    graph <- system.file("demodata/munich.graph", package = "INLA")
    gamma_prior <- function(b) list(prec = list(prior = "loggamma", param = c(1, b)))
    fit_munich <- function(hyper, scaled) {
        formula <- as.formula(paste("rent ~ -1",
            "+ f(location, model = 'besag', graph = graph, initial = 1, hyper = hyper, scale.model = scaled)",
            "+ f(year, model = 'rw2', values = 1918:2001, hyper = hyper, scale.model = scaled)",
            "+ f(floor_size, model = 'rw2', hyper = hyper, scale.model = scaled) +", covariates))
        inla(formula, data = munich, control.fixed = list(prec = 1))
    }
    fits$munich_unscaled <- fit_munich(gamma_prior(0.01), FALSE)
    fits$munich_scaled <- fit_munich(gamma_prior(0.01), TRUE)
    for (U in c(0.001, 0.1, 10, 30)) {
        fits[[paste0("U_", U)]] <- fit_munich(gamma_prior(U^2 * qgamma(0.001, 1, 1)), TRUE)
    }
    fits$munich_pc <- fit_munich(list(prec = list(prior = "pc.prec", param = c(1, 0.01))), TRUE)
    generic_formula <- as.formula(paste("rent ~ -1",
        "+ f(location, model = 'generic0', Cmatrix = C_location, rankdef = 1, constr = TRUE, initial = 1,",
        "hyper = gamma_prior(0.01))",
        "+ f(year, model = 'rw2', values = 1918:2001, hyper = gamma_prior(0.01), scale.model = TRUE)",
        "+ f(floor_size, model = 'rw2', hyper = gamma_prior(0.01), scale.model = TRUE) +", covariates))
    fits$munich_generic <- inla(generic_formula, data = munich, control.fixed = list(prec = 1))
    list(fits = fits, build = rinla_build())
}, smooth = smooth, munich = munich, C_location = C_location, covariates = covariates)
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
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- t(sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
}))
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|  | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|
| scaled_0.01 | -8.7e-07 | 6.2e-08 | 7.4e-06 |
| unscaled_0.01 | -6.6e-04 | 5.1e-05 | 5.1e-03 |
| scaled_1 | 3.6e-07 | 5.4e-07 | 7.8e-06 |
| unscaled_1 | 1.3e-06 | 7.9e-07 | 1.5e-05 |
| scaled_10 | 2.3e-06 | 1.0e-07 | 2.1e-05 |
| unscaled_10 | 7.6e-07 | 1.0e-07 | 2.1e-06 |
| munich_unscaled | -3.1e-02 | 5.5e-02 | 2.1e-01 |
| munich_scaled | 6.0e-03 | 5.6e-03 | 1.6e-02 |
| U_0.001 | -3.6e-05 | 8.7e-04 | 2.1e-02 |
| U_0.1 | -1.4e-02 | 1.3e-02 | 5.8e-02 |
| U_10 | -4.1e-03 | 5.7e-03 | 1.0e-01 |
| U_30 | 4.9e-04 | 1.7e-03 | 1.3e-02 |
| munich_pc | -9.0e-04 | 1.0e-03 | 3.0e-03 |
| munich_generic | 3.6e-03 | 2.1e-03 | 2.0e-02 |

As refits with the official program plus one fix and with earlier forks
show, the differences come from two fixes. The fix of the skewness
correction of the hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
changes the fits by less than 1e-4 posterior standard deviations. The
rest comes from the fix of the log posterior of the hyperparameters for
Gaussian data ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)).
R-INLA computes it from the likelihood’s expansion about zero, whose
terms cancel and lose digits; the fix takes the log densities at the
mode, the same in exact arithmetic. The lost digits change the simulated
function’s fits by less than 0.006 posterior standard deviations, and
the rents’ by up to 0.2, most of all for the unscaled model, where the
precision of the year effect has a heavy upper tail: its posterior
standard deviation is 147 with the official build and 187 with the
forked one.

## Summary

In this vignette we:

1.  Built the structure matrices of random walks of first and second
    order at given positions, and computed their generalised variances
    and marginal standard deviations with `inla.scale.model.internal`.
2.  Translated a gamma prior on a precision into an upper limit of the
    typical marginal standard deviation, for scaled and unscaled models.
3.  Smoothed a simulated function with scaled and unscaled random walks,
    with its covariate in three units, and found the scaled estimate the
    same in every unit.
4.  Fitted three IGMRFs to the rents of flats in Munich, scaled and
    unscaled, studied the sensitivity of the scaled fit to its prior,
    and gave the effects PC priors on the scale of the response.
5.  Scaled a structure matrix of our own with `inla.scale.model` for a
    `generic0` model, and scaled a graph of several components.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-fahrmeir2013regression" class="csl-entry">

Fahrmeir, Ludwig, Thomas Kneib, Stefan Lang, and Brian Marx. 2013.
*Regression: Models, Methods and Applications*. Springer Berlin
Heidelberg. <https://doi.org/10.1007/978-3-642-34333-9>.

</div>

<div id="ref-frenisterrantino2018note" class="csl-entry">

Freni-Sterrantino, Anna, Massimo Ventrucci, and Håvard Rue. 2018. “A
Note on Intrinsic Conditional Autoregressive Models for Disconnected
Graphs.” *Spatial and Spatio-Temporal Epidemiology* 26: 25–34.
<https://doi.org/10.1016/j.sste.2018.04.002>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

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

<div id="ref-riebler2016intuitive" class="csl-entry">

Riebler, Andrea, Sigrunn H Sørbye, Daniel Simpson, and Håvard Rue. 2016.
“An Intuitive Bayesian Spatial Model for Disease Mapping That Accounts
for Scaling.” *Statistical Methods in Medical Research* 25 (4): 1145–65.
<https://doi.org/10.1177/0962280216660421>.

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

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-sorbye2023scaling" class="csl-entry">

Sørbye, Sigrunn Holbek. 2023. *Scaling IGMRF-Models in R-INLA*. R-INLA
vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/scale-model.Rmd>.

</div>

<div id="ref-sorbye2014scaling" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2014. “Scaling Intrinsic
Gaussian Markov Random Field Priors in Spatial Modelling.” *Spatial
Statistics* 8: 39–51. <https://doi.org/10.1016/j.spasta.2013.06.004>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
