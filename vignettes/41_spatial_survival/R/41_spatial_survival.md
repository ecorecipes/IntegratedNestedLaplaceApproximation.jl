# Survival with a spatial field in R-INLA: leukaemia in north-west England
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [The field and the stack](#the-field-and-the-stack)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The covariates](#the-covariates)
  - [The relative risk](#the-relative-risk)
- [The Cox model](#the-cox-model)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Where patients live can affect their survival, through deprivation,
access to care or the environment, beyond what their recorded covariates
explain. A **spatial survival model** adds to the log hazard a field
$u(s)$ of the place of residence $s$. With a Weibull baseline, the
hazard of patient $i$ is

$$h_i(t) = \alpha t^{\alpha - 1} e^{\eta_i}, \qquad
\eta_i = \beta_0 + \beta_{\text{sex}}\, \text{sex}_i + \beta_{\text{age}}\, \text{age}_i +
\beta_{\text{wbc}}\, \text{wbc}_i + \beta_{\text{tpi}}\, \text{tpi}_i + u(s_i),$$

where $u$ is a Gaussian field with a Matérn covariance, represented by
the stochastic partial differential equation (SPDE) on a mesh (Lindgren
et al. 2011), and $e^{u(s)}$ is the relative risk of death of those
living at $s$. A Cox model replaces the Weibull baseline by a
piecewise-constant one, through its Poisson expansion (Martino et al.
2011).

| Term | Meaning |
|:---|:---|
| $h_i(t)$, $\alpha$ | the hazard of patient $i$ and the Weibull shape |
| $\eta_i$, $\boldsymbol\beta$ | the linear predictor and the covariates’ coefficients, log hazard ratios |
| $u(s)$ | the spatial field at residence $s$, with range $\rho$ and standard deviation $\sigma$ |
| $e^{u(s)}$ | the relative risk at $s$ |

The vignette follows the survival analysis of Krainski et al. (2019,
sec. 6.1), which fits a Weibull and a Cox model with a spatial field to
the survival of patients with acute myeloid leukaemia in north-west
England (Henderson et al. 2002), and Krainski (2024) for survival
responses in stacks. The data are R-INLA’s. The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and R (R Core
Team 2026), with meshes and basis functions from fmesher (Lindgren
2026), compared with the classical Cox model of the survival package
(Therneau 2026), with figures drawn by ggplot2 (Wickham 2016). The
[Julia vignette](../41_spatial_survival.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(fmesher)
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

`export_data.R` writes R-INLA’s `Leuk` data and the outline of the
region, the union of the 24 districts of `nwEngland`, simplified, to CSV
files, which both vignettes read.

``` r
leuk <- read.csv("../leuk.csv")
leuk$time <- leuk$time / 365
outline <- read.csv("../nwengland.csv")
head(leuk)
```

             time cens    xcoord    ycoord age sex   wbc   tpi district
    1 0.002739726    1 0.2050717 0.4972437  61  -1  13.3 -1.96        9
    2 0.002739726    1 0.2855568 0.8489526  76  -1 450.0 -3.39        7
    3 0.002739726    1 0.1764057 0.7364939  74  -1 154.0 -4.95        7
    4 0.002739726    1 0.2447630 0.2105843  79   1 500.0 -1.40       24
    5 0.002739726    1 0.3274531 0.9073870  83   1 160.0 -2.59        7
    6 0.002739726    1 0.6383682 0.3627343  81   1  30.4  0.03       11

The North West Leukaemia Register recorded 1043 adults diagnosed with
acute myeloid leukaemia in north-west England between 1982 and 1998
(Henderson et al. 2002). `time` is the time from diagnosis to death
(`cens` = 1) or censoring (`cens` = 0), here in years, as Weibull
likelihoods are better behaved for times of order 1 (Krainski et al.
2019, sec. 6.1). `xcoord` and `ycoord` are the residence, scaled to the
unit square; the covariates are `age`, `sex`, coded $-1$ and 1, the
white blood cell count at diagnosis `wbc`, truncated at 500, and `tpi`,
the Townsend deprivation index of the patient’s enumeration district,
higher for more deprived places.

``` r
c(patients = nrow(leuk), deaths = sum(leuk$cens), median_years = median(leuk$time))
```

        patients       deaths median_years 
    1043.0000000  879.0000000    0.5068493 

``` r
ring <- as.matrix(outline[outline$polygon == 1 & outline$ring == 1, c("x", "y")])
ggplot() +
    geom_polygon(aes(x, y), data = as.data.frame(ring), fill = "grey95", colour = "grey40") +
    geom_point(aes(xcoord, ycoord), data = leuk, size = 0.6) +
    coord_equal() +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-residence">

![](41_spatial_survival_files/figure-commonmark/fig-residence-1.png)

Figure 1: The patients’ residences, and the outline of north-west
England.

</div>

## The model

### The mesh

The mesh follows the region: an inner boundary, a non-convex hull of the
region’s polygon that extends it by 0.03 and smooths its concave
stretches, holds triangles with edges of at most 0.05, and an outer one,
0.25 farther out, coarser triangles that keep the SPDE’s boundary
effects away from the data (Krainski et al. 2019, sec. 2.6). The
triangles’ vertices include the residences, merged within 0.02:

``` r
region <- sf::st_sfc(sf::st_polygon(list(ring)))
residence <- cbind(leuk$xcoord, leuk$ycoord)
inner <- fm_nonconvex_hull(region, convex = 0.03, concave = 0.1, resolution = 50, format = "fm")
outer <- fm_nonconvex_hull(region, convex = 0.25, format = "fm")
mesh <- fm_mesh_2d_inla(residence, boundary = list(inner, outer), max.edge = c(0.05, 0.2), cutoff = 0.02)
c(nodes = mesh$n)
```

    nodes 
      900 

``` r
ggplot() +
    geom_fm(data = mesh) +
    geom_polygon(aes(x, y), data = as.data.frame(ring), fill = NA, colour = "red", linewidth = 0.6) +
    geom_point(aes(xcoord, ycoord), data = leuk, size = 0.3) +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-mesh">

![](41_spatial_survival_files/figure-commonmark/fig-mesh-1.png)

Figure 2: The mesh, the region’s outline (red) and the residences.

</div>

### The field and the stack

The field has penalised complexity (PC) priors on its range and standard
deviation (Fuglstad et al. 2019), $P(\rho < 0.05) = 0.01$ and
$P(\sigma > 1) = 0.01$, as in Krainski et al. (2019); the Weibull shape
has R-INLA’s default PC prior, and the fixed effects R-INLA’s default
priors, $N(0, 1000)$. The stack joins the projector matrix of the
residences, for the field, to the covariates, and holds the times and
the censoring indicators as data, from which the formula’s `inla.surv`
builds the response (Krainski 2024):

``` r
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.05, 0.01), prior.sigma = c(1, 0.01))
stack <- inla.stack(data = list(time = leuk$time, cens = leuk$cens), A = list(fm_basis(mesh, residence), 1),
                    effects = list(list(spatial = seq_len(spde$n.spde)),
                                   data.frame(a0 = 1, leuk[, c("age", "sex", "wbc", "tpi")])),
                    tag = "leuk")
formula <- inla.surv(time, cens) ~ 0 + a0 + sex + age + wbc + tpi + f(spatial, model = spde)
```

## Fitting the model

``` r
fit_weibull <- inla(formula, family = "weibullsurv", data = inla.stack.data(stack),
                    control.predictor = list(A = inla.stack.A(stack)),
                    control.compute = list(dic = TRUE, waic = TRUE))
```

## Results

### The covariates

``` r
fit_weibull$summary.fixed[, 1:5]
```

               mean           sd   0.025quant     0.5quant   0.975quant
    a0  -2.13625530 0.2046644509 -2.533656971 -2.139035719 -1.719892473
    sex  0.03601837 0.0345973569 -0.031846578  0.036026129  0.103839103
    age  0.03276186 0.0022245079  0.028409907  0.032758500  0.037132785
    wbc  0.00304364 0.0004582696  0.002145496  0.003043468  0.003942763
    tpi  0.02436933 0.0098295332  0.005116300  0.024360319  0.043673772

Age, the white blood cell count and deprivation raise the hazard of
death: by a factor of 1.39 for ten years of age, of 1.36 for a count 100
higher, and of 1.025 for each unit of the Townsend index, 1.46 between
the least and the most deprived districts. The sex makes little
difference.

``` r
fit_weibull$summary.hyperpar[, 1:5]
```

                                         mean         sd 0.025quant  0.5quant
    alpha parameter for weibullsurv 0.5993317 0.01601049  0.5683599 0.5991418
    Range for spatial               0.3199959 0.15785059  0.1203584 0.2854747
    Stdev for spatial               0.2923536 0.07386188  0.1732152 0.2836069
                                    0.975quant
    alpha parameter for weibullsurv  0.6313941
    Range for spatial                0.7244581
    Stdev for spatial                0.4620497

The Weibull shape is about 0.6: the hazard falls with time since
diagnosis. The field has a range of about a third of the region, and a
standard deviation of 0.3 on the log hazard.

### The relative risk

The posterior mean of the relative risk $e^{u(s)}$ at each mesh node
comes from the posterior marginal of the field there. `fm_evaluator`
projects them onto a grid, of which the points outside the outline are
left out:

``` r
relative_risk <- sapply(fit_weibull$marginals.random$spatial, function(m) inla.emarginal(exp, m))
inside <- function(px, py, ring) {
    n <- nrow(ring)
    result <- logical(length(px))
    for (i in seq_len(n)) {
        j <- if (i == 1) n else i - 1
        crosses <- ((ring[i, 2] > py) != (ring[j, 2] > py)) &
            (px < (ring[j, 1] - ring[i, 1]) * (py - ring[i, 2]) / (ring[j, 2] - ring[i, 2]) + ring[i, 1])
        result <- xor(result, crosses)
    }
    result
}
grid <- fm_evaluator(mesh, xlim = range(ring[, 1]), ylim = range(ring[, 2]), dims = c(150, 200))
on_grid <- function(values) {
    v <- as.vector(fm_evaluate(grid, values))
    v[!inside(rep(grid$x, length(grid$y)), rep(grid$y, each = length(grid$x)), ring)] <- NA
    v
}
risk_map <- data.frame(x = rep(grid$x, length(grid$y)), y = rep(grid$y, each = length(grid$x)),
                       risk = on_grid(relative_risk), sd = on_grid(fit_weibull$summary.random$spatial$sd))
range(risk_map$risk, na.rm = TRUE)
```

    [1] 0.5984678 1.4692915

``` r
map_plot <- function(value, title) {
    ggplot(risk_map[!is.na(risk_map[[value]]), ], aes(x, y, fill = .data[[value]])) +
        geom_raster() +
        geom_polygon(aes(x, y), data = as.data.frame(ring), fill = NA, colour = "grey30", inherit.aes = FALSE) +
        scale_fill_viridis_c(name = title) +
        coord_equal() +
        labs(x = NULL, y = NULL) +
        theme_minimal()
}
```

``` r
map_plot("risk", "relative risk")
```

<div id="fig-risk">

![](41_spatial_survival_files/figure-commonmark/fig-risk-1.png)

Figure 3: Posterior mean of the relative risk of death, $e^{u(s)}$, in
the Weibull model.

</div>

``` r
map_plot("sd", "sd")
```

<div id="fig-risk-sd">

![](41_spatial_survival_files/figure-commonmark/fig-risk-sd-1.png)

Figure 4: Posterior standard deviation of the field $u(s)$ in the
Weibull model.

</div>

The relative risk varies smoothly across the region, from about 0.6 to
1.5, beyond what age, blood count and deprivation explain: it is lowest
in the west, around the middle of the coast, and highest in the east and
the north. The field’s posterior standard deviation, from 0.2 to 0.33,
is smallest where many patients lived, in the south and on the western
coast, and largest in the sparsely populated north.

## The Cox model

The Cox model leaves the baseline hazard free: a step function on 25
intervals of equal length, whose log is a first-order random walk, here
with the PC prior of Rustand et al. (2026, sec. 2.12),
$P(\sigma_b > 0.5) = 0.01$ for the standard deviation of its steps.
`inla.coxph` expands the data into the Poisson model’s rows, one per
interval that a patient is at risk in, with the patient’s residence and
covariates repeated:

``` r
leuk$a0 <- 1
pc_prior <- list(prec = list(prior = "pc.prec", param = c(0.5, 0.01)))
hazard <- list(model = "rw1", n.intervals = 25, hyper = pc_prior)
formula0 <- inla.surv(time, cens) ~ 0 + a0 + sex + age + wbc + tpi
expansion <- inla.coxph(formula0, data = leuk, control.hazard = hazard)
c(rows = nrow(expansion$data))
```

    rows 
    3431 

The stack then holds the projector matrix of the expanded rows’
residences, the counts `y..coxph` and the times at risk `E`, and the
baseline hazard’s intervals with the covariates; its data, with the
cut-points `baseline.hazard.values` that the random walk’s `values`
name, go to a Poisson fit (Krainski et al. 2019, sec. 6.1):

``` r
stack_cox <- inla.stack(data = list(y..coxph = expansion$data$y..coxph, E = expansion$E),
                        A = list(fm_basis(mesh, cbind(expansion$data$xcoord, expansion$data$ycoord)), 1),
                        effects = list(list(spatial = seq_len(spde$n.spde)),
                                       expansion$data[c("baseline.hazard", "a0", "age", "sex", "wbc", "tpi")]),
                        tag = "cox")
data_cox <- c(inla.stack.data(stack_cox), expansion$data.list)
formula_cox <- update(expansion$formula, . ~ . + f(spatial, model = spde))
fit_cox <- inla(formula_cox, family = "poisson", data = data_cox, E = data_cox$E,
                control.predictor = list(A = inla.stack.A(stack_cox)),
                control.compute = list(dic = TRUE, waic = TRUE))
fit_cox$summary.hyperpar[, 1:5]
```

                                       mean         sd 0.025quant  0.5quant
    Precision for baseline.hazard 5.0428982 2.19261276  1.9899804 4.6385716
    Range for spatial             0.3452747 0.17295511  0.1284818 0.3069735
    Stdev for spatial             0.2930373 0.07395207  0.1728956 0.2845606
                                  0.975quant
    Precision for baseline.hazard 10.4453393
    Range for spatial              0.7896436
    Stdev for spatial              0.4620724

The field’s posterior barely changes. The coefficients of the
covariates, beside those of the Cox model without the field, fitted with
`family = "coxph"` with 25 and 400 intervals, and of the classical Cox
model, fitted by partial likelihood:

``` r
fit_cox0 <- inla(formula0, family = "coxph", data = leuk, control.hazard = hazard)
fit_cox400 <- inla(formula0, family = "coxph", data = leuk,
                   control.hazard = list(model = "rw1", n.intervals = 400, hyper = pc_prior))
fit_coxph <- coxph(Surv(time, cens) ~ sex + age + wbc + tpi, data = leuk)
covariates <- c("sex", "age", "wbc", "tpi")
data.frame(coxph = coef(fit_coxph)[covariates], "Cox, 400" = fit_cox400$summary.fixed[covariates, "mean"],
           Cox = fit_cox0$summary.fixed[covariates, "mean"],
           "Cox and field" = fit_cox$summary.fixed[covariates, "mean"],
           "Weibull and field" = fit_weibull$summary.fixed[covariates, "mean"], check.names = FALSE)
```

              coxph    Cox, 400         Cox Cox and field Weibull and field
    sex 0.026087942 0.027571953 0.028448511   0.034367984        0.03601837
    age 0.029617048 0.029918537 0.032010366   0.034806448        0.03276186
    wbc 0.003072442 0.003104469 0.003225991   0.003397155        0.00304364
    tpi 0.029284096 0.029335859 0.032630299   0.032079749        0.02436933

The models agree on the sizes of the effects of age, blood count and
deprivation, though not to two digits. The Cox models’ coefficients are
about a tenth larger than those of the partial likelihood, as the
baseline’s steps of 0.55 years are coarse where half the deaths happen,
in the first six months: with 400 intervals they are close to them. The
Weibull model’s effect of deprivation is smaller than the Cox models’.
The two models’ fields agree closely, with a correlation of 0.994 on the
grid:

``` r
c(correlation = cor(on_grid(fit_weibull$summary.random$spatial$mean), on_grid(fit_cox$summary.random$spatial$mean),
                    use = "complete.obs"))
```

    correlation 
      0.9943725 

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds of R-INLA and fmesher
that carry those fixes. This section refits the models with the forked
builds, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked builds through
the environment variable `INLA_FORK_LIB` (see the vignettes’ README),
and writes the summaries of both builds’ fits for the Julia vignette’s
comparison, with the classical Cox model’s estimates.

``` r
source("../../rinla_builds.R")
official_fits <- list(weibull = fit_weibull, cox = fit_cox, cox0 = fit_cox0)
write_rinla_results(official_fits, "official")
jsonlite::write_json(list(name = covariates, coef = unname(coef(fit_coxph)[covariates])), "results_survival.json",
                     auto_unbox = TRUE, digits = I(17), pretty = TRUE)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(leuk, ring) {
    library(fmesher)
    region <- sf::st_sfc(sf::st_polygon(list(ring)))
    residence <- cbind(leuk$xcoord, leuk$ycoord)
    inner <- fm_nonconvex_hull(region, convex = 0.03, concave = 0.1, resolution = 50, format = "fm")
    outer <- fm_nonconvex_hull(region, convex = 0.25, format = "fm")
    mesh <- fm_mesh_2d_inla(residence, boundary = list(inner, outer), max.edge = c(0.05, 0.2), cutoff = 0.02)
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.05, 0.01), prior.sigma = c(1, 0.01))
    stack <- inla.stack(data = list(time = leuk$time, cens = leuk$cens), A = list(fm_basis(mesh, residence), 1),
                        effects = list(list(spatial = seq_len(spde$n.spde)),
                                       data.frame(a0 = 1, leuk[, c("age", "sex", "wbc", "tpi")])),
                        tag = "leuk")
    compute <- list(dic = TRUE, waic = TRUE)
    weibull <- inla(inla.surv(time, cens) ~ 0 + a0 + sex + age + wbc + tpi + f(spatial, model = spde),
                    family = "weibullsurv", data = inla.stack.data(stack),
                    control.predictor = list(A = inla.stack.A(stack)), control.compute = compute)
    pc_prior <- list(prec = list(prior = "pc.prec", param = c(0.5, 0.01)))
    hazard <- list(model = "rw1", n.intervals = 25, hyper = pc_prior)
    formula0 <- inla.surv(time, cens) ~ 0 + a0 + sex + age + wbc + tpi
    expansion <- inla.coxph(formula0, data = leuk, control.hazard = hazard)
    stack_cox <- inla.stack(data = list(y..coxph = expansion$data$y..coxph, E = expansion$E),
                            A = list(fm_basis(mesh, cbind(expansion$data$xcoord, expansion$data$ycoord)), 1),
                            effects = list(list(spatial = seq_len(spde$n.spde)),
                                           expansion$data[c("baseline.hazard", "a0", "age", "sex", "wbc", "tpi")]),
                            tag = "cox")
    data_cox <- c(inla.stack.data(stack_cox), expansion$data.list)
    cox <- inla(update(expansion$formula, . ~ . + f(spatial, model = spde)), family = "poisson", data = data_cox,
                E = data_cox$E, control.predictor = list(A = inla.stack.A(stack_cox)), control.compute = compute)
    cox0 <- inla(formula0, family = "coxph", data = leuk, control.hazard = hazard)
    list(fits = list(weibull = weibull, cox = cox, cox0 = cox0), build = rinla_build(), nodes = mesh$n)
}, leuk = leuk, ring = ring)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

``` r
c(nodes = forked$nodes)
```

    nodes 
      900 

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and hyperparameters, in units of the
forked builds’ posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         | weibull |     cox |    cox0 |
|:------------------------|--------:|--------:|--------:|
| log marginal likelihood | 3.4e+00 | 6.8e-08 | 4.9e-08 |
| fixed effects (sd)      | 3.6e-03 | 4.1e-03 | 6.7e-03 |
| hyperparameters (sd)    | 4.1e-05 | 1.3e-05 | 2.8e-08 |

The Cox models differ by up to 7e-3 posterior standard deviations, in
their fixed effects, through the fix of the units of the variational
Bayes correction of the means (van Niekerk and Rue 2024) ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)),
as refits with the official program plus one fix show; the fix of the
skewness correction of the hyperparameters’ standard deviations ([R-INLA
bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
changes the last digits of their log marginal likelihoods. The Weibull
model differs by up to 4e-3 posterior standard deviations through the
same fix of the variational Bayes correction, and its log marginal
likelihood is higher by $\lambda - \log \lambda \approx 3.39$, for the
PC prior’s rate $\lambda = 5$: the official build’s PC prior on the
Weibull shape adds $\lambda$ where its density has $\log \lambda$
([R-INLA bug
029](https://github.com/ecorecipes/r-inla/tree/fix/029-pc-alphaw-lambda-not-log-lambda)).
Through the rounding of R-INLA’s optimisation, the constant also moves
the hyperparameters by up to 5e-4 posterior standard deviations, and the
fix of the censored terms of survival likelihoods, which the forked
build takes from the log survival function rather than from differences
of the distribution function ([R-INLA bug
126](https://github.com/ecorecipes/r-inla/tree/fix/126-survival-truncation-precision-loss)),
moves them back by about as much. The forked fmesher builds the same
mesh, of 900 nodes.

## Summary

In this vignette we:

1.  Read the survival of patients with acute myeloid leukaemia, their
    residences and covariates, and the outline of their region.
2.  Built a mesh inside non-convex hulls of the region.
3.  Fitted a Weibull model with a spatial field through a stack that
    holds the survival times as data.
4.  Interpreted the covariates’ hazard ratios, and mapped the relative
    risk of the field.
5.  Fitted a Cox model with the same field, by expanding the data into a
    Poisson model and stacking the expanded rows’ projector matrix.
6.  Compared the models’ coefficients with each other and with the
    classical Cox model, and their fields.
7.  Refitted the models with the forked builds of R-INLA and fmesher,
    and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-henderson2002modeling" class="csl-entry">

Henderson, Robin, Silvia Shimakura, and David Gorst. 2002. “Modeling
Spatial Variation in Leukemia Survival Data.” *Journal of the American
Statistical Association* 97 (460): 965–72.
<https://doi.org/10.1198/016214502388618753>.

</div>

<div id="ref-krainski2024spde" class="csl-entry">

Krainski, Elias T. 2024. *SPDE Example with Multiple Kind of Outcomes*.
R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/SPDE2mdatasurv.Rmd>.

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

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

</div>

<div id="ref-martino2011approximate" class="csl-entry">

Martino, Sara, Rupali Akerkar, and Håvard Rue. 2011. “Approximate
Bayesian Inference for Survival Models.” *Scandinavian Journal of
Statistics* 38 (3): 514–28.
<https://doi.org/10.1111/j.1467-9469.2010.00715.x>.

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
