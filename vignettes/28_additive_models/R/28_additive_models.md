# Generalised additive models in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Linear effects](#linear-effects)
  - [Smooth effects](#smooth-effects)
  - [Spatial effects](#spatial-effects)
  - [Hyperparameters](#hyperparameters)
- [A binary additive model](#a-binary-additive-model)
- [The link to mgcv](#the-link-to-mgcv)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

An **additive model** replaces the linear terms of a regression by
smooth functions of the covariates, one per covariate, added on the
scale of the linear predictor (Wood 2017; Fahrmeir et al. 2013):

$$g(\mu_i) = \mathbf{z}_i^\top \boldsymbol\beta + f_1(x_{1i}) + f_2(x_{2i}) + \dots + s(r_i),$$

where $g$ is the link function of a generalised linear model,
$\mathbf{z}_i$ are covariates with linear effects, and each $f_k$ is a
smooth function. A **geoadditive** model adds a spatial effect $s(r_i)$
of the region $r_i$ of observation $i$. In a Bayesian additive model,
each $f_k$ is a latent Gaussian field with a prior that penalises
roughness, such as a second-order random walk on the values of the
covariate, and the spatial effect is an intrinsic conditional
autoregression on the regions’ neighbourhood graph (Besag 1974): a
Gaussian Markov random field (Rue and Held 2005). Fahrmeir and Lang
(2001) developed these models with Markov random field priors, and with
integrated nested Laplace approximations they are latent Gaussian models
like any other.

| Term | Prior | R-INLA |
|:---|:---|:---|
| linear effect $\beta_k z_k$ | $N(0, 1000)$ | `z` in the formula |
| smooth effect $f_k(x_k)$ | second-order random walk | `f(x, model = "rw2")` |
| spatial effect $s(r)$ | intrinsic CAR (Besag) on a graph | `f(r, model = "besag", graph = g)` |

The vignette follows the chapter on additive models of Wang et al.
(2018, ch. 9): the Munich rent data of Fahrmeir et al. (2013), as
distributed with R-INLA (Rue and Held 2005, ch. 4), and the binary
responses of the kyphosis data of Chambers and Hastie (2017), from
brinla (Faraway et al. 2023). The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et
al. 2017, 2026; van Niekerk et al. 2023) and R (R Core Team 2026), with
mgcv (Wood 2017) for comparison and figures drawn by ggplot2 (Wickham
2016). The [Julia vignette](../28_additive_models.qmd) fits the same
models with IntegratedNestedLaplaceApproximation.jl.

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

The Munich rent data, R-INLA’s `Munich` exported by the vignettes’
`export_data.R` (with `_` in place of the `.` in the variables’ names),
give the net rent per square metre of 2035 flats in Munich, with the
flat’s size, the year of construction of its building, its subquarter,
and dummies for its location, equipment and number of rooms (Fahrmeir et
al. 2013; Rue and Held 2005, ch. 4):

``` r
munich <- read.csv("../munich.csv")
head(munich[, 1:8], 3)
```

       rent floor_size year location Gute_Wohnlage Beste_Wohnlage Keine_Wwv
    1 12.90         30 1960      366             0              0         0
    2 10.89         37 1957       52             0              0         0
    3  3.32         32 1957      140             0              0         0
      Keine_Zh
    1        0
    2        0
    3        0

``` r
c(flats = nrow(munich), subquarters_with_flats = length(unique(munich$location)))
```

                     flats subquarters_with_flats 
                      2035                    312 

The 380 subquarters and their neighbours are in R-INLA’s graph file
`munich.graph`; 312 of them have flats in the data.

``` r
graph <- inla.read.graph("../munich.graph")
c(subquarters = graph$n, mean_neighbours = mean(graph$nnbs))
```

        subquarters mean_neighbours 
         380.000000        4.563158 

The kyphosis data are distributed with brinla under the GNU General
Public License, so they are not part of this repository: this vignette
downloads them from brinla’s repository, at a fixed commit, and writes
the CSV file that the Julia vignette reads (render this vignette first).

``` r
brinla <- "https://raw.githubusercontent.com/julianfaraway/brinla/80c4ea33c4319f194d9212e8b9dfde34396be662"
if (!file.exists("../kyphosis.rda")) {
    download.file(paste0(brinla, "/data/kyphosis.rda"), "../kyphosis.rda", mode = "wb", quiet = TRUE)
}
load("../kyphosis.rda")
write.csv(kyphosis, "../kyphosis.csv", row.names = FALSE)
head(kyphosis, 3)
```

      Age StartVert NumVert Kyphosis
    1  71         5       3        0
    2 158        14       3        0
    3 128         5       4        1

For each of 83 children who had corrective spinal surgery, `Kyphosis` is
1 if a forward curvature of the spine, kyphosis, was present after the
operation, `Age` is the child’s age in months, `NumVert` the number of
vertebrae involved and `StartVert` the topmost vertebra operated on
(Chambers and Hastie 2017).

``` r
table(kyphosis = kyphosis$Kyphosis)
```

    kyphosis
     0  1 
    65 18 

## The model

For the rents, as Wang et al. (2018), the linear effects are those of
the location and equipment dummies and of the number of rooms, with one
level for each number of rooms and no intercept; the year of
construction and the floor size have RW2 effects, defined at every year
from 1918 to 2001 and every size from 17 to 185 square metres
(`values`), and the subquarter a Besag effect on the graph:

$$\text{rent}_i = \mathbf{z}_i^\top \boldsymbol\beta + f_1(\text{year}_i) + f_2(\text{size}_i) + s(\text{location}_i) + \varepsilon_i .$$

The smooth and spatial effects are constrained to sum to zero (R-INLA’s
default), so that the rooms’ levels carry the mean rent, and scaled
(`scale.model = TRUE`), so that their precisions’ default priors mean
the same for each (Sørbye and Rue 2014).

## Fitting the model

``` r
formula <- rent ~ -1 + Gute_Wohnlage + Beste_Wohnlage + Keine_Wwv + Keine_Zh + Kein_Badkach + Besond_Bad +
    Gehobene_Kueche + zim1 + zim2 + zim3 + zim4 + zim5 + zim6 +
    f(year, model = "rw2", values = 1918:2001, scale.model = TRUE) +
    f(floor_size, model = "rw2", values = 17:185, scale.model = TRUE) +
    f(location, model = "besag", graph = "../munich.graph", scale.model = TRUE)
fit_munich <- inla(formula, data = munich, control.predictor = list(compute = TRUE),
                   control.compute = list(dic = TRUE, waic = TRUE))
summary(fit_munich)
```

    Time used:
        Pre = 3.51, Running = 4.8, Post = 0.115, Total = 8.43 
    Fixed effects:
                      mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    Gute_Wohnlage    0.622 0.109      0.407    0.623      0.836  0.623   0
    Beste_Wohnlage   1.772 0.317      1.150    1.772      2.394  1.772   0
    Keine_Wwv       -1.944 0.278     -2.490   -1.944     -1.398 -1.944   0
    Keine_Zh        -1.372 0.191     -1.747   -1.372     -0.998 -1.372   0
    Kein_Badkach    -0.550 0.115     -0.776   -0.550     -0.325 -0.550   0
    Besond_Bad       0.495 0.160      0.180    0.495      0.809  0.495   0
    Gehobene_Kueche  1.135 0.175      0.793    1.135      1.478  1.135   0
    zim1             7.933 0.292      7.360    7.933      8.505  7.933   0
    zim2             8.212 0.226      7.769    8.212      8.653  8.212   0
    zim3             8.035 0.203      7.636    8.035      8.432  8.035   0
    zim4             7.605 0.209      7.194    7.605      8.014  7.605   0
    zim5             7.734 0.321      7.105    7.734      8.362  7.734   0
    zim6             7.514 0.565      6.405    7.514      8.622  7.514   0

    Random effects:
      Name    Model
        year RW2 model
       floor_size RW2 model
       location Besags ICAR model

    Model hyperparameters:
                                              mean     sd 0.025quant 0.5quant
    Precision for the Gaussian observations  0.273  0.009      0.255    0.272
    Precision for year                      10.347 16.615      0.757    5.546
    Precision for floor_size                 0.745  0.519      0.167    0.613
    Precision for location                   3.248  1.144      1.627    3.045
                                            0.975quant  mode
    Precision for the Gaussian observations      0.291 0.271
    Precision for year                          50.266 1.914
    Precision for floor_size                     2.101 0.405
    Precision for location                       6.066 2.668

    Deviance Information Criterion (DIC) ...............: 8517.17
    Deviance Information Criterion (DIC, saturated) ....: 2125.78
    Effective number of parameters .....................: 91.11

    Watanabe-Akaike information criterion (WAIC) ...: 8521.42
    Effective number of parameters .................: 91.02

    Marginal log-Likelihood:  -5601.88 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Linear effects

``` r
fit_munich$summary.fixed[, 1:5]
```

                          mean        sd 0.025quant   0.5quant 0.975quant
    Gute_Wohnlage    0.6222918 0.1093512  0.4067121  0.6226795  0.8356744
    Beste_Wohnlage   1.7719855 0.3172046  1.1497952  1.7720197  2.3939807
    Keine_Wwv       -1.9439615 0.2783935 -2.4899426 -1.9439547 -1.3980191
    Keine_Zh        -1.3722092 0.1909061 -1.7465374 -1.3722304 -0.9977605
    Kein_Badkach    -0.5504443 0.1147994 -0.7755983 -0.5504373 -0.3253300
    Besond_Bad       0.4945288 0.1601419  0.1804588  0.4945337  0.8085705
    Gehobene_Kueche  1.1354330 0.1747463  0.7927450  1.1354299  1.4781385
    zim1             7.9326544 0.2918134  7.3602475  7.9327129  8.5047245
    zim2             8.2115386 0.2256449  7.7685930  8.2117304  8.6534038
    zim3             8.0350654 0.2032453  7.6355470  8.0354596  8.4323584
    zim4             7.6045109 0.2091662  7.1935433  7.6048271  8.0136919
    zim5             7.7339640 0.3206031  7.1049722  7.7340618  8.3624004
    zim6             7.5138698 0.5653177  6.4051656  7.5138890  8.6224645

A flat in a good location rents for about 0.62 more per square metre
than one in an average location, and one in a very good location for
about 1.8 more. The lack of warm water or of central heating lowers the
rent by about 1.9 and 1.4, and a bathroom without tiles by about 0.55,
while special bathroom features and a refined kitchen raise it by about
0.49 and 1.1. With no intercept, `zim1` to `zim6` are the levels of
flats with one to six rooms, from about 7.5 to 8.2, which differ little
once the floor size is allowed for.

### Smooth effects

The posterior means and pointwise 95% credible intervals of the effects
of the year of construction and of the floor size
(<a href="#fig-smooths" class="quarto-xref">Figure 1</a>):

``` r
smooth_of <- function(name, label) {
    s <- fit_munich$summary.random[[name]]
    data.frame(effect = label, x = s$ID, mean = s$mean, lower = s$"0.025quant", upper = s$"0.975quant")
}
smooths <- rbind(smooth_of("year", "year of construction"), smooth_of("floor_size", "floor size (square metres)"))
ggplot(smooths, aes(x)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), fill = "steelblue", alpha = 0.3) +
    geom_line(aes(y = mean), colour = "steelblue4") +
    facet_wrap(~ effect, scales = "free_x") +
    labs(x = NULL, y = "effect on rent per square metre") +
    theme_minimal()
```

<div id="fig-smooths">

![](28_additive_models_files/figure-commonmark/fig-smooths-1.svg)

Figure 1: Posterior means (lines) and pointwise 95% credible intervals
(bands) of the effects of the year of construction and of the floor size
on the rent per square metre.

</div>

The rent per square metre falls steeply with the floor size up to about
50 square metres and changes little beyond: small flats are dearer per
square metre. It is lowest for buildings of the 1930s and rises steadily
for newer ones. The bands widen at large floor sizes, where there are
few flats.

### Spatial effects

The Besag effect has a value for each of the 380 subquarters, including
the 68 without flats in the data, whose values come from their
neighbours. <a href="#fig-subquarters" class="quarto-xref">Figure 2</a>
orders them by their posterior means:

``` r
s <- fit_munich$summary.random$location
s$observed <- ifelse(s$ID %in% munich$location, "with flats", "without flats")
s$rank <- rank(s$mean, ties.method = "first")
ggplot(s, aes(rank, mean, colour = observed)) +
    geom_linerange(aes(ymin = `0.025quant`, ymax = `0.975quant`), alpha = 0.5) +
    geom_point(size = 0.6) +
    scale_colour_manual(values = c("with flats" = "steelblue4", "without flats" = "darkorange")) +
    labs(x = "subquarter, ordered by its posterior mean", y = "effect on rent per square metre", colour = NULL) +
    theme_minimal()
```

<div id="fig-subquarters">

![](28_additive_models_files/figure-commonmark/fig-subquarters-1.png)

Figure 2: Posterior means and 95% credible intervals of the effects of
the 380 subquarters, in increasing order, for subquarters with and
without flats in the data.

</div>

The subquarters’ effects spread over about two units of rent per square
metre, but their intervals overlap widely. The subquarters without flats
take their means from their neighbours and have wider intervals.

### Hyperparameters

The posterior medians of the standard deviations of the noise and of the
three effects’ increments:

``` r
1 / sqrt(fit_munich$summary.hyperpar[, "0.5quant"])
```

    [1] 1.9163662 0.4246358 1.2774421 0.5730899

The noise’s standard deviation, about 1.9 per square metre, is large
next to the effects: most of the variation of the rents is between
flats. With scaled random walks and a scaled Besag effect, the others
are typical marginal standard deviations of each effect: about 0.4 for
the year, 1.3 for the floor size and 0.6 for the subquarter.

## A binary additive model

For the kyphosis data, Wang et al. (2018) fit a logistic additive model
with RW2 effects of the three covariates, at their distinct values:

$$\text{logit}\, P(\text{Kyphosis}_i = 1) = \beta_0 + f_1(\text{Age}_i) + f_2(\text{StartVert}_i) + f_3(\text{NumVert}_i) .$$

``` r
fit_gam <- inla(Kyphosis ~ 1 + f(Age, model = "rw2") + f(StartVert, model = "rw2") + f(NumVert, model = "rw2"),
                family = "binomial", data = kyphosis, control.predictor = list(compute = TRUE),
                control.compute = list(waic = TRUE))
fit_gam$summary.hyperpar[, 1:5]
```

                                mean       sd 0.025quant 0.5quant 0.975quant
    Precision for Age       22746.84 19594.34   3281.891 17247.82   74547.56
    Precision for StartVert 21857.32 24067.64   1428.310 14294.43   85754.08
    Precision for NumVert   22065.29 24188.60   1475.915 14485.02   86287.98

The effect of age (<a href="#fig-age" class="quarto-xref">Figure 3</a>)
rises and then falls, which suggests a quadratic term in a parametric
model:

``` r
age <- fit_gam$summary.random$Age
ggplot(age, aes(ID)) +
    geom_ribbon(aes(ymin = `0.025quant`, ymax = `0.975quant`), fill = "steelblue", alpha = 0.3) +
    geom_line(aes(y = mean), colour = "steelblue4") +
    labs(x = "age (months)", y = "effect on the log odds") +
    theme_minimal()
```

<div id="fig-age">

![](28_additive_models_files/figure-commonmark/fig-age-1.svg)

Figure 3: Posterior mean (line) and pointwise 95% credible intervals
(band) of the effect of age on the log odds of kyphosis.

</div>

``` r
kyphosis$Age2 <- kyphosis$Age^2
fit_quadratic <- inla(Kyphosis ~ 1 + StartVert + NumVert + Age + Age2, family = "binomial", data = kyphosis,
                      control.predictor = list(compute = TRUE), control.compute = list(waic = TRUE))
fit_quadratic$summary.fixed[, 1:5]
```

                         mean           sd    0.025quant      0.5quant   0.975quant
    (Intercept) -5.6671283192 2.0379464124 -9.6614298900 -5.6671283192 -1.672826748
    StartVert   -0.2281789630 0.0708402093 -0.3670232218 -0.2281789630 -0.089334704
    NumVert      0.5590947797 0.2191091752  0.1296486876  0.5590947797  0.988540872
    Age          0.1035942123 0.0334280204  0.0380764964  0.1035942123  0.169111928
    Age2        -0.0005044034 0.0001830628 -0.0008631999 -0.0005044034 -0.000145607

``` r
c(additive = fit_gam$waic$waic, quadratic = fit_quadratic$waic$waic)
```

     additive quadratic 
     66.40807  66.19835 

The two models fit about equally well by WAIC: the smooth effect of age
is close to a quadratic, and with 83 children and 18 cases the data
cannot tell the two apart.

## The link to mgcv

The random walks are discrete versions of the roughness penalties of
penalised regression splines, and a Gaussian Markov random field on a
graph is the Bayesian form of mgcv’s Markov random field smooth (Wood
2017; Fahrmeir et al. 2013). mgcv fits the same kind of model by
penalised likelihood, with its smoothing parameters estimated by
restricted maximum likelihood:

``` r
fit_mgcv <- mgcv::gam(Kyphosis ~ s(Age) + s(StartVert) + s(NumVert, k = 5), family = binomial, data = kyphosis,
                      method = "REML")
summary(fit_mgcv)$s.table
```

                      edf   Ref.df   Chi.sq    p-value
    s(Age)       2.824340 3.537756 7.364858 0.08667598
    s(StartVert) 2.132837 2.653973 9.412784 0.01814348
    s(NumVert)   1.000036 1.000070 3.918850 0.04775413

mgcv’s effective degrees of freedom describe the same shapes: a curve of
about three degrees of freedom for age, two for the topmost vertebra,
and a straight line for the number of vertebrae.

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
official_fits <- list(munich = fit_munich, gam = fit_gam, quadratic = fit_quadratic)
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
forked <- with_rinla_fork(function(munich, kyphosis) {
    formula <- rent ~ -1 + Gute_Wohnlage + Beste_Wohnlage + Keine_Wwv + Keine_Zh + Kein_Badkach + Besond_Bad +
        Gehobene_Kueche + zim1 + zim2 + zim3 + zim4 + zim5 + zim6 +
        f(year, model = "rw2", values = 1918:2001, scale.model = TRUE) +
        f(floor_size, model = "rw2", values = 17:185, scale.model = TRUE) +
        f(location, model = "besag", graph = "../munich.graph", scale.model = TRUE)
    fits <- list(
        munich = inla(formula, data = munich, control.predictor = list(compute = TRUE),
                      control.compute = list(dic = TRUE, waic = TRUE)),
        gam = inla(Kyphosis ~ 1 + f(Age, model = "rw2") + f(StartVert, model = "rw2") + f(NumVert, model = "rw2"),
                   family = "binomial", data = kyphosis, control.predictor = list(compute = TRUE),
                   control.compute = list(waic = TRUE)),
        quadratic = inla(Kyphosis ~ 1 + StartVert + NumVert + Age + Age2, family = "binomial", data = kyphosis,
                         control.predictor = list(compute = TRUE), control.compute = list(waic = TRUE)))
    list(fits = fits, build = rinla_build())
}, munich = munich, kyphosis = kyphosis)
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
| munich    |                 4.3e-02 |            1.7e-02 |              9.5e-02 |
| gam       |                -2.9e-05 |            3.1e-04 |              1.0e-04 |
| quadratic |                 1.9e-07 |            3.3e-02 |                    — |

Refits with builds that differ by one fix name the fixes behind the
differences:

- The rents model’s differences, 0.1 posterior standard deviations in
  the precision of the floor size’s effect, 0.02 in the fixed effects
  and 0.04 in the log marginal likelihood, come mostly from the fix of
  the log posterior of the hyperparameters for all-Gaussian data, which
  R-INLA took from an expansion of the likelihood whose terms cancel
  ([R-INLA bug
  131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)).
  Here the fix changes the log posterior only in its last digits, but
  enough to change the path of the search for its mode, which stops
  elsewhere in the flat posterior of the precisions of the year’s and
  the floor size’s effects, where the log posterior is 0.06 lower
  (below). The integration design and the hyperparameters’ marginals are
  built around that point.
- Where its optimiser stalls, R-INLA’s search for the mode takes a
  “stupid search”, which steps away from the current point with a step
  that should grow at each attempt, but in the official build grows only
  once ([R-INLA bug
  111](https://github.com/ecorecipes/r-inla/tree/fix/111-stupid-search-counter)).
  This moves the precision of the year’s effect by 4e-2 posterior
  standard deviations.
- The fixed effects of the quadratic logistic model differ by up to 3e-2
  posterior standard deviations, and its fitted probabilities by up to
  0.3, through the units of R-INLA’s variational Bayes correction of the
  means (van Niekerk and Rue 2024) ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)):
  the squared age, up to 59,049, has a coefficient of tiny variance,
  whose correction the official build damps. The fix of the correction’s
  Newton steps’ matrix, which the official program forms before the
  iterations and never updates ([R-INLA bug
  137](https://github.com/ecorecipes/r-inla/tree/fix/137-vb-mean-correction-hessian-never-updated)),
  moves them by a further 2e-3.
- The logistic additive model differs by up to 3e-4 posterior standard
  deviations, in its fixed effect, through the same fix of the
  variational Bayes correction’s matrix (137); its hyperparameters
  differ by up to 1e-4, and its log marginal likelihood by 3e-5, through
  the fix of the step of the likelihoods’ curvatures ([R-INLA bug
  136](https://github.com/ecorecipes/r-inla/tree/fix/136-likelihood-derivative-step-rounding-noise)),
  which moves the last digits of the search for their mode, and in the
  last digits through the skewness correction of the hyperparameters’
  standard deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).

The two builds’ modes of the rents model’s hyperparameters, on R-INLA’s
internal scale, and the log posterior there:

``` r
modes <- sapply(list(official = fit_munich, forked = forked$fits$munich),
                function(fit) c(fit$mode$theta, "log posterior" = fit$misc$log.posterior.mode))
knitr::kable(modes, digits = 4)
```

|                                             |   official |     forked |
|:--------------------------------------------|-----------:|-----------:|
| Log precision for the Gaussian observations |    -1.3031 |    -1.3003 |
| Log precision for year                      |     1.5819 |     1.7442 |
| Log precision for floor_size                |    -0.4471 |    -0.2795 |
| Log precision for location                  |     1.0751 |     1.0611 |
| log posterior                               | -5600.6334 | -5600.6921 |

Neither search reaches the mode. R-INLA ends its search when an
iteration improves the log posterior by less than `tolerance.f`, 0.002
by default, an absolute amount, which a flat posterior meets far from
its mode: the forked build’s search ends where the norm of the gradient
is still 0.99, 0.065 below the mode in log posterior, and the official
build’s 0.006 below. The likelihood is Gaussian, so this is not noise in
the log posterior, nor a bug. A search restarted where it ended,
`control.inla = list(restart = 3)`, or one with a smaller `tolerance`,
such as `1e-5`, reaches the mode or comes close to it; with
`restart = 3`, the forked build’s 0.975 quantile of the floor size’s
precision moves by 0.47 posterior standard deviations.

## Summary

In this vignette we:

1.  Fitted a geoadditive model of the Munich rents, with linear effects
    of the flats’ location and equipment, RW2 effects of the year of
    construction and the floor size on grids of `values`, and a Besag
    effect of the subquarter on its neighbourhood graph.
2.  Drew the smooth effects with pointwise credible bands, and the
    subquarters’ effects, including those of subquarters without flats.
3.  Fitted a logistic additive model of kyphosis, and compared it by
    WAIC with a parametric model that the smooth effect of age
    suggested.
4.  Related the random walks and the Besag effect to the penalised
    regression splines and Markov random field smooths of mgcv.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-besag1974spatial" class="csl-entry">

Besag, Julian. 1974. “Spatial Interaction and the Statistical Analysis
of Lattice Systems.” *Journal of the Royal Statistical Society Series B:
Statistical Methodology* 36 (2): 192–225.
<https://doi.org/10.1111/j.2517-6161.1974.tb00999.x>.

</div>

<div id="ref-chambers2017statistical" class="csl-entry">

Chambers, John M., and Trevor J. Hastie, eds. 2017. *Statistical Models
in S*. Routledge. <https://doi.org/10.1201/9780203738535>.

</div>

<div id="ref-fahrmeir2013regression" class="csl-entry">

Fahrmeir, Ludwig, Thomas Kneib, Stefan Lang, and Brian Marx. 2013.
*Regression: Models, Methods and Applications*. Springer Berlin
Heidelberg. <https://doi.org/10.1007/978-3-642-34333-9>.

</div>

<div id="ref-fahrmeir2001bayesian" class="csl-entry">

Fahrmeir, Ludwig, and Stefan Lang. 2001. “Bayesian Inference for
Generalized Additive Mixed Models Based on Markov Random Field Priors.”
*Journal of the Royal Statistical Society Series C: Applied Statistics*
50 (2): 201–20. <https://doi.org/10.1111/1467-9876.00229>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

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
