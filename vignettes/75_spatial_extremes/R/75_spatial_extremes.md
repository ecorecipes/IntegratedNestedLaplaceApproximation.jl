# Spatial threshold exceedances with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [The tail and its prior](#the-tail-and-its-prior)
  - [Maps of a high quantile](#maps-of-a-high-quantile)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

The amounts by which observations exceed a high threshold, such as daily
rainfall above 20 mm, have approximately a **generalised Pareto** (GP)
distribution,

$$P(Y \le y) = 1 - \left(1 + \xi \frac{y}{\sigma}\right)^{-1/\xi}, \quad y > 0,$$

with scale $\sigma > 0$ and **tail** parameter $\xi$: the tail is heavy
for $\xi > 0$ and exponentially light in the limit $\xi \to 0$ (Coles
2001, ch. 4; Davison and Smith 1990). Its $p$ quantile is
$q_p = \sigma \{(1 - p)^{-\xi} - 1\}/\xi$. R-INLA links the linear
predictor to the log of one quantile, by default the median,
$q_\alpha = e^{\eta}$ with $\alpha = 0.5$, so that
$\sigma = \xi q_\alpha / \{(1 - \alpha)^{-\xi} - 1\}$ (Opitz et al.
2018). A high quantile, such as a return level, is then a multiple of
the modelled one,

$$q_p = q_\alpha \, c_p(\xi), \qquad
c_p(\xi) = \frac{(1 - p)^{-\xi} - 1}{(1 - \alpha)^{-\xi} - 1},$$

whose factor $c_p(\xi)$ grows quickly with $\xi$. With a spatial field
in the linear predictor, the distribution of the exceedances, and so its
high quantiles, vary in space (Opitz et al. 2018).

| Term | Meaning |
|:---|:---|
| $y_{ij}$ | the $j$-th exceedance at site $s_i$ |
| $\eta_{ij} = \log q_{0.5} = \beta_0 + \beta_1 x_{ij} + u(s_i)$ | the log median: an intercept, a covariate and a Matérn field |
| $\xi$ | the tail parameter, the same everywhere |
| $q_p(s) = e^{\beta_0 + u(s)} c_p(\xi)$ | the $p$ quantile at $s$ where $x = 0$ |

The vignette follows the section on extremes of Krainski et al. (2019,
sec. 6.2), with exceedances simulated as theirs, and maps a high
quantile, as Opitz et al. (2018) do. The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026), with the field’s mesh from fmesher
(Lindgren 2026), in R (R Core Team 2026), with figures drawn by ggplot2
(Wickham 2016). The [Julia vignette](../75_spatial_extremes.qmd) fits
the same models with IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(fmesher)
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

The vignettes’ `generate_data.jl` simulates the exceedances as Krainski
et al. (2019, sec. 6.2.2) do: at 200 sites of the unit square, GP
exceedances with tail $\xi = 0.3$ and median $e^{\eta}$, where
$\eta = 1 + 2x + u(s)$, with a standard normal covariate $x$ and a
Matérn field $u$ ($\nu = 1$) of range 0.7 and standard deviation 2.
Krainski et al. (2019) draw a new field for each of 40 replicates, as
for weather that changes from day to day; here each site has 10
exceedances, and the field, the same for all of them, is a property of
the site, like its climate. `lattice.csv` holds the simulated field on a
lattice of the square, for the maps.

``` r
exceedances <- read.csv("../exceedances.csv")
lattice <- read.csv("../lattice.csv")
sites <- unique(exceedances[, c("site", "s1", "s2")])
c(sites = nrow(sites), exceedances = nrow(exceedances))
```

          sites exceedances 
            200        2000 

``` r
summary(log(exceedances$y))
```

        Min.  1st Qu.   Median     Mean  3rd Qu.     Max. 
    -10.6830  -0.2143   1.8318   1.7902   3.9292  12.4005 

The exceedances span ten orders of magnitude, from $2 \times 10^{-5}$ to
$2.4 \times 10^{5}$ (their logarithms are summarised above): the median
varies with the covariate and the field by factors of $e^{\pm 4}$ and
more, and the tail is heavy. The sites with the largest exceedances lie
where the field is high
(<a href="#fig-data" class="quarto-xref">Figure 1</a>).

``` r
largest <- aggregate(y ~ site + s1 + s2, data = exceedances, FUN = max)
ggplot() +
    geom_tile(aes(s1, s2, fill = field), data = lattice) +
    geom_point(aes(s1, s2, colour = log(y)), data = largest, size = 1.6) +
    scale_fill_gradient(name = "field", low = "grey95", high = "grey35") +
    scale_colour_viridis_c(name = "log largest") +
    coord_equal(expand = FALSE) +
    theme_minimal()
```

<div id="fig-data">

![](75_spatial_extremes_files/figure-commonmark/fig-data-1.png)

Figure 1: The simulated field (grey) and the sites, coloured by the log
of their largest exceedance.

</div>

## The model

The mesh of Krainski et al. (2019, sec. 6.2.3) has the sites among its
nodes, with edges up to 0.05 in the square and up to 0.1 beyond it:

``` r
mesh <- fm_mesh_2d(loc = as.matrix(sites[, c("s1", "s2")]), cutoff = 0.05,
                   max.edge = c(0.05, 0.1))
mesh$n
```

    [1] 641

The field has the penalised complexity (PC) priors of Krainski et al.
(2019; Fuglstad et al. 2019), with medians of 0.7 for the range and 1
for the standard deviation: $P(\rho < 0.7) = 0.5$ and
$P(\sigma > 1) = 0.5$. Each exceedance takes the field at its site,
through the projector matrix, and the stack holds the intercept and the
covariate:

``` r
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.7, 0.5), prior.sigma = c(1, 0.5))
exceedance_stack <- function(data) {
    A <- fm_basis(mesh, as.matrix(data[, c("s1", "s2")]))
    inla.stack(data = list(y = data$y), A = list(A, 1),
               effects = list(list(field = 1:mesh$n), list(intercept = 1, x = data$x)))
}
```

The tail parameter has R-INLA’s prior for it, a PC prior that shrinks it
towards the exponential tail, $\xi = 0$ (Simpson et al. 2017; Opitz et
al. 2018; Castro-Camilo et al. 2022): the distance
$d(\xi) = \xi \sqrt{2/(1 - \xi)}$ from the base model has an exponential
distribution with rate $\lambda$, restricted to $\xi$ in $[0, 0.5)$
(`pc.gevtail`). Its prior probabilities that $\xi$ exceeds 0.2 and the
simulation’s 0.3, for R-INLA’s default rate, 7, and a much weaker one,
1:

``` r
tail_distance <- function(xi) xi * sqrt(2 / (1 - xi))
pc_tail_above <- function(xi, lambda) {
    (exp(-lambda * tail_distance(xi)) - exp(-lambda * tail_distance(0.5))) /
        (1 - exp(-lambda * tail_distance(0.5)))
}
rbind(rate_7 = pc_tail_above(c(0.2, 0.3), 7), rate_1 = pc_tail_above(c(0.2, 0.3), 1))
```

                [,1]       [,2]
    rate_7 0.1084941 0.02784827
    rate_1 0.5711157 0.37075932

## Fitting the models

The model is fitted to all the exceedances with the default prior on the
tail, and, to see the prior’s role, with the weaker one; then both are
fitted to a tenth of the data, the first exceedance of each site. The
rate of the tail’s prior is the first parameter of its `hyper` entry,
and the interval the other two:

``` r
gp_fit <- function(data, lambda) {
    stack <- exceedance_stack(data)
    inla(y ~ 0 + intercept + x + f(field, model = spde), family = "gp",
         data = inla.stack.data(stack), control.predictor = list(A = inla.stack.A(stack)),
         control.family = list(control.link = list(quantile = 0.5),
                               hyper = list(tail = list(param = c(lambda, 0, 0.5)))))
}
tenth <- exceedances[!duplicated(exceedances$site), ]
fit <- gp_fit(exceedances, 7)
fit_weak <- gp_fit(exceedances, 1)
fit_tenth <- gp_fit(tenth, 7)
fit_tenth_weak <- gp_fit(tenth, 1)
summary(fit)
```

    Time used:
        Pre = 0.798, Running = 1.27, Post = 0.0803, Total = 2.15 
    Fixed effects:
               mean    sd 0.025quant 0.5quant 0.975quant  mode   kld
    intercept 1.770 1.822     -2.191    1.775      5.703 1.774 0.001
    x         2.049 0.029      1.992    2.049      2.107 2.049 0.000

    Random effects:
      Name    Model
        field SPDE2 model

    Model hyperparameters:
                                            mean    sd 0.025quant 0.5quant
    Tail parameter for the gp observations 0.344 0.029      0.285    0.345
    Range for field                        0.903 0.274      0.517    0.855
    Stdev for field                        2.097 0.536      1.309    2.011
                                           0.975quant  mode
    Tail parameter for the gp observations      0.398 0.344
    Range for field                             1.582 0.754
    Stdev for field                             3.396 1.820

    Marginal log-Likelihood:  -7177.97 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### The parameters

``` r
truth <- c(intercept = 1, x = 2, tail = 0.3, range = 0.7, sd = 2)
cbind(truth, rbind(fit$summary.fixed[, 1:5], fit$summary.hyperpar[, 1:5]))
```

              truth      mean        sd 0.025quant  0.5quant 0.975quant
    intercept   1.0 1.7703524 1.8221787 -2.1912836 1.7751954  5.7026450
    x           2.0 2.0490516 0.0293210  1.9915696 2.0490451  2.1065705
    tail        0.3 0.3438141 0.0290392  0.2849461 0.3445828  0.3984953
    range       0.7 0.9034360 0.2744153  0.5170678 0.8546564  1.5818275
    sd          2.0 2.0967860 0.5361104  1.3088000 2.0111524  3.3963545

The covariate’s effect, 2.05 (95% credible interval 1.99 to 2.11), the
tail parameter, 0.34 (0.29 to 0.40), the field’s range, 0.90 (0.52 to
1.58), and its standard deviation, 2.1 (1.3 to 3.4), are close to the
simulation’s 2, 0.3, 0.7 and 2. The intercept, 1.8 ($-2.2$ to 5.7), is
uncertain: the field’s range is about the width of the square, so the
data cannot tell its mean over the square from the intercept.

### The tail and its prior

The posterior of the tail parameter under each prior, with all the
exceedances and with a tenth of them, and the posterior means of the
factors $c_{0.99}(\xi)$ and $c_{0.999}(\xi)$ that turn the median into
the 0.99 and 0.999 quantiles:

``` r
tail_factor <- function(p) function(xi) ((1 - p)^(-xi) - 1) / ((1 - 0.5)^(-xi) - 1)
tail_summary <- function(fit) {
    m <- fit$marginals.hyperpar[[1]]
    c(mean = inla.emarginal(identity, m), q0.025 = inla.qmarginal(0.025, m),
      q0.975 = inla.qmarginal(0.975, m), c0.99 = inla.emarginal(tail_factor(0.99), m),
      c0.999 = inla.emarginal(tail_factor(0.999), m))
}
tails <- rbind(all_rate_7 = tail_summary(fit), all_rate_1 = tail_summary(fit_weak),
               tenth_rate_7 = tail_summary(fit_tenth),
               tenth_rate_1 = tail_summary(fit_tenth_weak))
round(tails, 3)
```

                  mean q0.025 q0.975  c0.99 c0.999
    all_rate_7   0.344  0.285  0.398 14.432 36.565
    all_rate_1   0.356  0.296  0.412 14.905 38.659
    tenth_rate_7 0.177  0.049  0.337  9.848 19.410
    tenth_rate_1 0.279  0.113  0.430 12.570 29.537

With all 2000 exceedances the prior hardly matters: the posterior mean
of the tail parameter is 0.34 under R-INLA’s default prior and 0.36
under the weak one, and the 0.999 quantile is 37 and 39 times the
median, against 30 for the simulation’s $\xi = 0.3$. With 200
exceedances the default prior pulls the tail parameter down to 0.18 (95%
credible interval 0.05 to 0.34), and the 0.999 quantile to 19 times the
median; the weak prior gives 0.28 (0.11 to 0.43) and 30 times
(<a href="#fig-tail" class="quarto-xref">Figure 2</a>). The PC prior’s
shrinkage towards an exponential tail guards against the large tail
parameters that a few exceedances can suggest, at the cost of
underestimating a heavy tail: with few exceedances, high quantiles
depend on the prior.

``` r
pc_density <- function(xi, lambda) {
    jacobian <- sqrt(2) * (1 - xi / 2) / (1 - xi)^1.5
    lambda * exp(-lambda * tail_distance(xi)) * jacobian / (1 - exp(-lambda * tail_distance(0.5)))
}
xi <- seq(0.001, 0.499, length.out = 300)
posterior <- function(fit) inla.dmarginal(xi, fit$marginals.hyperpar[[1]])
curves <- rbind(
    data.frame(xi, density = posterior(fit), curve = "posterior, all", rate = "7"),
    data.frame(xi, density = posterior(fit_weak), curve = "posterior, all", rate = "1"),
    data.frame(xi, density = posterior(fit_tenth), curve = "posterior, a tenth", rate = "7"),
    data.frame(xi, density = posterior(fit_tenth_weak), curve = "posterior, a tenth", rate = "1"),
    data.frame(xi, density = pc_density(xi, 7), curve = "prior", rate = "7"),
    data.frame(xi, density = pc_density(xi, 1), curve = "prior", rate = "1"))
ggplot(curves, aes(xi, density, colour = curve, linetype = rate)) +
    geom_line() +
    geom_vline(xintercept = 0.3, colour = "grey60") +
    scale_linetype_manual(name = "prior's rate", values = c("7" = "solid", "1" = "dashed")) +
    labs(x = expression(xi), y = "density", colour = NULL) +
    theme_minimal()
```

<div id="fig-tail">

![](75_spatial_extremes_files/figure-commonmark/fig-tail-1.svg)

Figure 2: Posterior densities of the tail parameter with all the
exceedances and with a tenth of them, and the PC priors of rate 7
(solid) and 1 (dashed); the grey line is the simulation’s 0.3.

</div>

### Maps of a high quantile

The log of the $p$ quantile where $x = 0$ is
$\beta_0 + u(s) + \log c_p(\xi)$. Its posterior mean is the sum of the
posterior means of its terms, which the marginals give: that of the
intercept, that of the field at $s$, projected from the mesh’s nodes,
and the mean of $\log c_p(\xi)$ under the posterior of the tail. On the
lattice, for $p = 0.99$, against the simulation’s:

``` r
A_lattice <- fm_basis(mesh, as.matrix(lattice[, c("s1", "s2")]))
log_quantile <- function(fit, p) {
    tail_term <- inla.emarginal(function(xi) log(tail_factor(p)(xi)), fit$marginals.hyperpar[[1]])
    intercept <- fit$summary.fixed["intercept", "mean"]
    as.vector(intercept + A_lattice %*% fit$summary.random$field$mean) + tail_term
}
simulated <- 1 + lattice$field + log(tail_factor(0.99)(0.3))
estimated <- log_quantile(fit, 0.99)
c(mean_error = mean(estimated - simulated), rmse = sqrt(mean((estimated - simulated)^2)))
```

    mean_error       rmse 
     0.1396312  0.4477782 

``` r
maps <- rbind(data.frame(lattice[, c("s1", "s2")], map = "simulated", value = simulated),
              data.frame(lattice[, c("s1", "s2")], map = "posterior mean", value = estimated))
maps$map <- factor(maps$map, levels = c("simulated", "posterior mean"))
ggplot(maps, aes(s1, s2, fill = value)) +
    geom_tile() +
    facet_wrap(~ map) +
    scale_fill_viridis_c(name = "log quantile") +
    scale_x_continuous(breaks = c(0, 0.5, 1)) +
    coord_equal(expand = FALSE) +
    theme_minimal() +
    theme(panel.spacing = unit(1.5, "lines"))
```

<div id="fig-quantiles">

![](75_spatial_extremes_files/figure-commonmark/fig-quantiles-1.png)

Figure 3: The log of the 0.99 quantile of the exceedances where the
covariate is 0: simulated, and its posterior mean.

</div>

The posterior mean follows the simulated quantile’s pattern
(<a href="#fig-quantiles" class="quarto-xref">Figure 3</a>), with an
error whose mean is 0.14 and whose root mean square is 0.45 on the log
scale. Most of the mean error comes from the tail: the tail parameter’s
posterior, around 0.34 rather than 0.3, raises the log of the 0.99
quantile by about 0.11 everywhere. The rest comes from the estimates of
the intercept and the field, which the exceedances at 200 sites smooth.

## Official and forked R-INLA

The fits above use R-INLA and fmesher as installed, their official
builds. The Julia package fixes a number of their bugs, listed with
their fixes in [upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds that carry those
fixes. This section refits the models with the forked builds, in a
separate R process, and names the fix behind each difference. The helper
`rinla_builds.R` finds the forked builds through the environment
variable `INLA_FORK_LIB` (see the vignettes’ README), and writes the
summaries of both builds’ fits for the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(all = fit, all_weak = fit_weak, tenth = fit_tenth,
                      tenth_weak = fit_tenth_weak)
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
forked <- with_rinla_fork(function(exceedances, tenth, mesh) {
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.7, 0.5), prior.sigma = c(1, 0.5))
    gp_fit <- function(data, lambda) {
        A <- fmesher::fm_basis(mesh, as.matrix(data[, c("s1", "s2")]))
        stack <- inla.stack(data = list(y = data$y), A = list(A, 1),
                            effects = list(list(field = 1:mesh$n),
                                           list(intercept = 1, x = data$x)))
        inla(y ~ 0 + intercept + x + f(field, model = spde), family = "gp",
             data = inla.stack.data(stack), control.predictor = list(A = inla.stack.A(stack)),
             control.family = list(control.link = list(quantile = 0.5),
                                   hyper = list(tail = list(param = c(lambda, 0, 0.5)))))
    }
    fits <- list(all = gp_fit(exceedances, 7), all_weak = gp_fit(exceedances, 1),
                 tenth = gp_fit(tenth, 7), tenth_weak = gp_fit(tenth, 1))
    list(fits = fits, build = rinla_build())
}, exceedances = exceedances, tenth = tenth, mesh = mesh)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-80a32a9"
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

|            | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:-----------|------------------------:|-------------------:|---------------------:|
| all        |                -5.8e-08 |            2.6e-07 |              3.7e-07 |
| all_weak   |                -9.2e-08 |            2.5e-07 |              3.5e-07 |
| tenth      |                -3.8e-07 |            5.4e-07 |              8.6e-06 |
| tenth_weak |                -8.4e-07 |            1.8e-07 |              3.3e-06 |

The builds agree to within $9 \times 10^{-6}$ posterior standard
deviations, and their log marginal likelihoods to within $10^{-6}$. Fits
with the official program plus a single fix show which fixes explain the
differences:

- the fix of the skewness correction of the hyperparameters’ standard
  deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
  accounts for those of the hyperparameters and of the log marginal
  likelihoods, and, with a tenth of the data, for all but
  $3 \times 10^{-8}$ of the others;
- the fix of the units of the variational Bayes correction of the means
  (van Niekerk and Rue 2024) ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
  accounts for those of the fixed effects with all the data, up to
  $3 \times 10^{-7}$ posterior standard deviations.

The official program with these two fixes, and that of R-INLA bug 054,
which changes nothing here, gives the forked builds’ fits exactly; the
fixes of fmesher change nothing either.

## Summary

In this vignette we:

1.  Read exceedances simulated at 200 sites: generalised Pareto, with a
    median that varies with a covariate and a spatial field.
2.  Linked the linear predictor to the log of the median, with a Matérn
    field on a mesh through the projector matrix, and fitted the model.
3.  Compared the posterior of the tail parameter under R-INLA’s default
    PC prior and a weaker one, with all the exceedances and with a tenth
    of them, and the high quantiles that follow from it.
4.  Mapped the log of the 0.99 quantile from the posterior means of the
    intercept and the field and the posterior of the tail.
5.  Refitted the models with the forked builds of R-INLA and fmesher,
    and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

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

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-vanniekerk2024low" class="csl-entry">

Niekerk, Janet van, and Håvard Rue. 2024. “Low-Rank Variational Bayes
Correction to the Laplace Method.” *Journal of Machine Learning
Research* 25 (62): 1–25. <https://jmlr.org/papers/v25/21-1405.html>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
