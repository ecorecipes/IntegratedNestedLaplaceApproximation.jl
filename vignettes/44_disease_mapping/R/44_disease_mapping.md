# Disease mapping with the BYM2 model in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [Random effects](#random-effects)
  - [Fitted values](#fitted-values)
- [Exceedance probabilities](#exceedance-probabilities)
- [A smooth effect of smoking](#a-smooth-effect-of-smoking)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

**Disease mapping** estimates how the risk of a disease varies over a
set of areas, such as districts, from the counts of cases or deaths in
each. The simplest estimate, the ratio of observed to expected counts,
is noisy where the expected counts are small, and a map of it mostly
shows that noise. A Bayesian hierarchical model instead lets each area
borrow strength from its neighbours (Moraga 2019, ch. 5).

With $Y_i$ deaths and $E_i$ expected deaths in area $i$, the standard
model has Poisson counts, a log-linear relative risk $\theta_i$ and a
spatial random effect $b_i$:

$$Y_i \sim \text{Poisson}(E_i \theta_i), \qquad
\log \theta_i = \beta_0 + \beta_1 x_i + b_i .$$

In the **BYM** model (Besag et al. 1991), $b_i$ is the sum of a
spatially structured effect, an intrinsic conditional autoregression
(Besag 1974), and an unstructured one. The **BYM2** model (Riebler et
al. 2016) writes the same sum with a single standard deviation $\sigma$
and a mixing parameter $\phi$, the proportion of the variance that is
spatial:

$$b_i = \sigma \left( \sqrt{\phi}\, u_{\star i} + \sqrt{1 - \phi}\, v_i \right),$$

where $u_\star$ is the structured effect scaled to unit variance (Sørbye
and Rue 2014) and $v_i \sim N(0, 1)$. Both parameters have a clear
meaning, so they take penalised complexity (PC) priors (Simpson et al.
2017).

| Term | Meaning |
|:---|:---|
| $\theta_i$ | relative risk of area $i$ against the whole country |
| $\beta_0$, $\beta_1$ | overall log risk, and the effect of a covariate $x_i$ |
| $\sigma$ | standard deviation of the area effects $b_i$ |
| $\phi$ | proportion of the variance of $b_i$ that is spatially structured |

This vignette follows the steps of Moraga’s tutorial on areal data
(Moraga 2019, chs 5 and 6): standardised ratios, a BYM2 model with PC
priors, maps of the relative risks, and exceedance probabilities.
Gómez-Rubio (2020, sec. 7.2) fits the BYM model and other models for
areal data in the same way. The data are the deaths from oral cavity
cancer in Germany of Knorr-Held and Raßer (2000), also analysed by Rue
and Held (2005). The model is fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2026, 2017;
Martins et al. 2013; Lindgren and Rue 2015; van Niekerk et al. 2023), an
R (R Core Team 2026) package, with maps drawn by ggplot2 (Wickham 2016)
and sf (Pebesma 2018). The [Julia vignette](../44_disease_mapping.qmd)
fits the same models with IntegratedNestedLaplaceApproximation.jl (Frost
2026) in Julia (Bezanson et al. 2017).

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(Matrix)
library(ggplot2)
library(sf)
```

    Linking to GEOS 3.14.1, GDAL 3.8.5, PROJ 9.5.1; sf_use_s2() is TRUE

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. TAUCS also
avoids the expired evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The data have one row for each of the 544 districts of Germany: the
number of deaths from oral cavity cancer in 1986–1990, `Y`, the expected
number `E`, computed from the district’s population so that the expected
counts add up to the observed total, and `x`, an index of smoking
consumption (from 3 to 97) (Knorr-Held and Raßer 2000; Rue and Held
2005). Smoking is rarely measured directly in such studies, and a proxy
takes its place; Natário and Knorr-Held (2003), for example, used lung
cancer mortality.

``` r
germany <- read.csv("../germany.csv")
head(germany, 5)
```

      region         E  Y  x
    1      1  7.965008  8 56
    2      2 22.836219 22 65
    3      3 22.094716 19 50
    4      4  7.919352  3 63
    5      5 13.139889 14 65

Two districts are **neighbours** if they share a border. The graph of
neighbours is stored as its edges $i < j$, from which we build its
adjacency matrix:

``` r
edges <- read.csv("../germany_graph.csv")
n <- nrow(germany)
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(n, n))
neighbours <- rowSums(W)
c(districts = n, pairs = nrow(edges), fewest_neighbours = min(neighbours),
  most_neighbours = max(neighbours))
```

            districts             pairs fewest_neighbours   most_neighbours 
                  544              1416                 1                11 

The **standardised mortality ratio** (SMR), $Y_i / E_i$, is the simplest
estimate of the relative risk. It ranges from 0 to 2.6:

``` r
germany$SMR <- germany$Y / germany$E
summary(germany[, c("Y", "E", "x", "SMR")])
```

           Y                E                 x              SMR        
     Min.   :  0.00   Min.   :  1.211   Min.   : 3.00   Min.   :0.0000  
     1st Qu.:  4.00   1st Qu.:  5.164   1st Qu.:38.00   1st Qu.:0.7094  
     Median :  9.00   Median :  9.130   Median :51.00   Median :0.9362  
     Mean   : 13.39   Mean   : 13.388   Mean   :49.98   Mean   :0.9703  
     3rd Qu.: 16.25   3rd Qu.: 15.690   3rd Qu.:61.00   3rd Qu.:1.1729  
     Max.   :215.00   Max.   :184.463   Max.   :97.00   Max.   :2.5546  

To map it we read the districts’ boundaries, one row per vertex, and
make a polygon of each ring. Some districts surround a city, so the map
draws the districts in reverse order, which puts the cities on top.

``` r
boundaries <- read.csv("../germany_map.csv")
ring <- function(r) {
    m <- as.matrix(r[, c("x", "y")])
    if (any(m[1, ] != m[nrow(m), ])) m <- rbind(m, m[1, ])
    list(m)
}
districts <- st_sf(region = seq_len(n),
                   geometry = st_sfc(lapply(split(boundaries, boundaries$region), function(d)
                       st_multipolygon(lapply(split(d, d$ring), ring)))))
districts <- districts[rev(seq_len(n)), ]
district_map <- function(values, title, limits = NULL) {
    districts$value <- values[districts$region]
    ggplot(districts) +
        geom_sf(aes(fill = value), colour = "white", linewidth = 0.05) +
        scale_fill_viridis_c(name = NULL, limits = limits) +
        labs(title = title) +
        theme_minimal() +
        theme(axis.text = element_blank(), panel.grid = element_blank())
}
```

``` r
district_map(germany$SMR, "SMR")
```

<div id="fig-smr">

![](44_disease_mapping_files/figure-commonmark/fig-smr-1.png)

Figure 1: Standardised mortality ratios of oral cavity cancer in the
districts of Germany, 1986–1990.

</div>

The map is patchy: neighbouring districts often have very different
ratios, many of them based on a handful of deaths.

## The model

The deaths in district $i$ are Poisson with mean $E_i \theta_i$, and the
log relative risk has an intercept, a linear effect of smoking and a
BYM2 effect:

$$\log \theta_i = \beta_0 + \beta_1 x_i + b_i, \qquad
b_i = \sigma \left( \sqrt{\phi}\, u_{\star i} + \sqrt{1 - \phi}\, v_i \right).$$

The structured effect $u$ is an intrinsic conditional autoregression on
the graph of neighbours (Besag 1974; Besag et al. 1991): given the
others, $u_i$ is normal with the mean of its $n_i$ neighbours and
variance $1/n_i$, and $\sum_i u_i = 0$. Scaling it so that the geometric
mean of its marginal variances is 1 gives $u_\star$, so that $\sigma$ is
the standard deviation of $b$ whatever the graph (Sørbye and Rue 2014;
Riebler et al. 2016).

The PC priors shrink the model towards a simpler one (Simpson et al.
2017): $\sigma$ towards 0, no area effect, with $P(\sigma > 1) = 0.01$;
and $\phi$ towards 0, unstructured noise only, with
$P(\phi < 0.5) = 2/3$, the choice of Riebler et al. (2016). In R-INLA
the prior on $\sigma$ is given for the precision $\tau = 1/\sigma^2$ of
the effect. The intercept has a flat prior, and $\beta_1$ a vague normal
one.

``` r
hyper <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)),
              phi = list(prior = "pc", param = c(0.5, 2 / 3)))
formula <- Y ~ 1 + x + f(region, model = "bym2", graph = W, hyper = hyper)
```

## Fitting the model

`inla()` takes the formula, the data, the likelihood and the expected
counts. `control.predictor` asks for the fitted values, and
`control.compute` for DIC, WAIC and the posterior marginals of the
fitted values:

``` r
fit <- inla(formula, family = "poisson", data = germany, E = E,
            control.predictor = list(compute = TRUE),
            control.compute = list(dic = TRUE, waic = TRUE, return.marginals.predictor = TRUE))
summary(fit)
```

    Time used:
        Pre = 1.54, Running = 1.07, Post = 0.091, Total = 2.7 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -0.383 0.066     -0.512   -0.383     -0.254 -0.383   0
    x            0.007 0.001      0.004    0.007      0.009  0.007   0

    Random effects:
      Name    Model
        region BYM2 model

    Model hyperparameters:
                           mean    sd 0.025quant 0.5quant 0.975quant   mode
    Precision for region 34.872 7.955     22.066   33.919     53.219 31.996
    Phi for region        0.873 0.104      0.599    0.903      0.989  0.967

    Deviance Information Criterion (DIC) ...............: 2742.51
    Deviance Information Criterion (DIC, saturated) ....: 588.25
    Effective number of parameters .....................: 98.50

    Watanabe-Akaike information criterion (WAIC) ...: 2735.63
    Effective number of parameters .................: 77.17

    Marginal log-Likelihood:  -1109.81 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects

``` r
fit$summary.fixed
```

                        mean          sd   0.025quant     0.5quant   0.975quant
    (Intercept) -0.383217634 0.065734852 -0.512342908 -0.383170935 -0.254352535
    x            0.006785561 0.001268555  0.004292568  0.006786748  0.009271773
                        mode          kld
    (Intercept) -0.383169397 9.251129e-10
    x            0.006786742 1.296946e-09

Smoking increases the risk. The relative risk for 10 more points of the
index is $\exp(10 \beta_1)$, about 1.07, with its 95% credible interval:

``` r
round(exp(10 * unlist(fit$summary.fixed["x", c("mean", "0.025quant", "0.975quant")])), 3)
```

          mean 0.025quant 0.975quant 
         1.070      1.044      1.097 

### Hyperparameters

``` r
fit$summary.hyperpar
```

                               mean        sd 0.025quant   0.5quant 0.975quant
    Precision for region 34.8720935 7.9552475 22.0655257 33.9190594 53.2187612
    Phi for region        0.8728866 0.1037683  0.5991036  0.9025998  0.9887953
                               mode
    Precision for region 31.9959152
    Phi for region        0.9669645

The precision $\tau$ corresponds to a standard deviation of the area
effects of about $1/\sqrt{\tau}$:

``` r
round(1 / sqrt(fit$summary.hyperpar["Precision for region", "mean"]), 3)
```

    [1] 0.169

Most of their variance is spatially structured. The posterior of $\phi$
is well away from its prior, which put two thirds of its mass below 0.5:

``` r
phi <- as.data.frame(inla.smarginal(fit$marginals.hyperpar[["Phi for region"]]))
ggplot(phi, aes(x, y)) +
    geom_line(linewidth = 1) +
    labs(x = expression(phi), y = "density") +
    theme_minimal()
```

<div id="fig-phi">

![](44_disease_mapping_files/figure-commonmark/fig-phi-1.svg)

Figure 2: Posterior density of the proportion of spatially structured
variance, $\phi$.

</div>

### Random effects

The summaries of the BYM2 effect have $2n$ rows: first the area effects
$b_i$, then the scaled structured effects $u_{\star i}$.

``` r
effects <- fit$summary.random$region
b <- effects[1:n, ]
head(b, 5)
```

      ID       mean        sd 0.025quant   0.5quant  0.975quant       mode
    1  1 -0.1931947 0.2194116 -0.6233838 -0.1935175  0.23882964 -0.1935154
    2  2 -0.2039444 0.1462402 -0.4907773 -0.2040529  0.08350675 -0.2040522
    3  3 -0.1488086 0.1228832 -0.3897028 -0.1490163  0.09325726 -0.1490175
    4  4 -0.3081139 0.1517452 -0.6098621 -0.3068624 -0.01330142 -0.3068286
    5  5 -0.2072037 0.1385474 -0.4784198 -0.2075479  0.06597787 -0.2075440
               kld
    1 6.864242e-09
    2 2.817123e-09
    3 7.975548e-09
    4 2.397232e-08
    5 7.467284e-09

``` r
district_map(b$mean, "b")
```

<div id="fig-b">

![](44_disease_mapping_files/figure-commonmark/fig-b-1.png)

Figure 3: Posterior means of the area effects b of the BYM2 model.

</div>

### Fitted values

With the expected counts as an offset, the fitted values are the
relative risks $\theta_i$:

``` r
rr <- fit$summary.fitted.values
germany$RR <- rr$mean
germany$RR_width <- rr$`0.975quant` - rr$`0.025quant`
summary(germany[, c("SMR", "RR", "RR_width")])
```

          SMR               RR            RR_width     
     Min.   :0.0000   Min.   :0.6652   Min.   :0.2269  
     1st Qu.:0.7094   1st Qu.:0.8616   1st Qu.:0.4042  
     Median :0.9362   Median :0.9517   Median :0.4542  
     Mean   :0.9703   Mean   :0.9787   Mean   :0.4989  
     3rd Qu.:1.1729   3rd Qu.:1.0595   3rd Qu.:0.5540  
     Max.   :2.5546   Max.   :1.9867   Max.   :1.3772  

``` r
district_map(germany$RR, "relative risk")
```

<div id="fig-rr">

![](44_disease_mapping_files/figure-commonmark/fig-rr-1.png)

Figure 4: Posterior means of the relative risks.

</div>

The model shrinks the SMRs towards the risk of the neighbouring
districts, and most where the expected counts are small:

``` r
ggplot(germany, aes(SMR, RR)) +
    geom_point(aes(size = E), alpha = 0.5) +
    geom_abline(linetype = "dashed", colour = "grey") +
    scale_size_area(max_size = 4, guide = "none") +
    labs(x = "SMR", y = "posterior mean relative risk") +
    theme_minimal()
```

<div id="fig-shrinkage">

![](44_disease_mapping_files/figure-commonmark/fig-shrinkage-1.png)

Figure 5: Posterior mean relative risk against the SMR, with points
sized by the expected number of deaths.

</div>

## Exceedance probabilities

A map of posterior means does not show how sure we are that a district’s
risk is high. The **exceedance probability** $P(\theta_i > c \mid y)$
does (Richardson et al. 2004; Moraga 2019, ch. 6). From the posterior
marginals of the relative risks, with $c = 1.2$, a risk 20% above the
country’s:

``` r
germany$exceedance <- sapply(fit$marginals.fitted.values, function(m) 1 - inla.pmarginal(1.2, m))
c(above_0_8 = sum(germany$exceedance > 0.8), below_0_2 = sum(germany$exceedance < 0.2))
```

    above_0_8 below_0_2 
           18       431 

``` r
district_map(germany$exceedance, expression(P(theta > 1.2)), limits = c(0, 1))
```

<div id="fig-exceedance">

![](44_disease_mapping_files/figure-commonmark/fig-exceedance-1.png)

Figure 6: Posterior probabilities that the relative risk exceeds 1.2.

</div>

Districts with probabilities near 1 very likely have a risk above 1.2,
and those near 0 very likely do not; those near 0.5 are uncertain.

## A smooth effect of smoking

The effect of smoking need not be linear. A second-order random walk on
the values of the index (Rue and Held 2005), scaled as the structured
effect is and with the same PC prior on its standard deviation, lets the
data choose its shape:

``` r
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
fit_rw2 <- inla(Y ~ 1 + f(region, model = "bym2", graph = W, hyper = hyper) +
                    f(x, model = "rw2", scale.model = TRUE, hyper = pc),
                family = "poisson", data = germany, E = E,
                control.predictor = list(compute = TRUE),
                control.compute = list(dic = TRUE, waic = TRUE))
fit_rw2$summary.hyperpar
```

                                mean           sd 0.025quant     0.5quant
    Precision for region   35.110937 8.060186e+00 22.1476567   34.1414754
    Phi for region          0.871312 1.047263e-01  0.5954701    0.9012122
    Precision for x      5808.953890 3.073322e+04 50.1357810 1081.7233020
                           0.975quant       mode
    Precision for region    53.709608 32.1889414
    Phi for region           0.988662  0.9665347
    Precision for x      39695.181292 97.5226052

``` r
s <- fit_rw2$summary.random$x
ggplot(s, aes(ID, mean)) +
    geom_ribbon(aes(ymin = `0.025quant`, ymax = `0.975quant`), alpha = 0.25) +
    geom_line(linewidth = 1) +
    labs(x = "smoking index x", y = expression("effect on log" ~ theta)) +
    theme_minimal()
```

<div id="fig-smooth">

![](44_disease_mapping_files/figure-commonmark/fig-smooth-1.svg)

Figure 7: Smooth effect of the smoking index on the log relative risk:
posterior mean and 95% credible interval.

</div>

The deviance information criterion (DIC, Spiegelhalter et al. 2002) and
the widely applicable information criterion (WAIC, Watanabe 2010)
compare the two models; smaller is better:

``` r
data.frame(model = c("linear effect of smoking", "smooth effect of smoking"),
           DIC = c(fit$dic$dic, fit_rw2$dic$dic), WAIC = c(fit$waic$waic, fit_rw2$waic$waic))
```

                         model      DIC     WAIC
    1 linear effect of smoking 2742.515 2735.626
    2 smooth effect of smoking 2743.871 2737.298

The smooth effect is close to linear, and the linear model has slightly
smaller DIC and WAIC: a linear effect of smoking is enough here.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits both models with the forked
build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variable `INLA_FORK_LIB` (see the vignettes’ README),
and writes the summaries of both builds’ fits for the Julia vignette’s
comparison.

``` r
source("../../rinla_builds.R")
write_rinla_results(list(bym2 = fit, bym2_rw2 = fit_rw2), "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(germany, W) {
    hyper <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)),
                  phi = list(prior = "pc", param = c(0.5, 2 / 3)))
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    fit_model <- function(formula) {
        inla(formula, family = "poisson", data = germany, E = E,
             control.predictor = list(compute = TRUE),
             control.compute = list(dic = TRUE, waic = TRUE))
    }
    fits <- list(bym2 = fit_model(Y ~ 1 + x + f(region, model = "bym2", graph = W, hyper = hyper)),
                 bym2_rw2 = fit_model(Y ~ 1 + f(region, model = "bym2", graph = W, hyper = hyper) +
                                          f(x, model = "rw2", scale.model = TRUE, hyper = pc)))
    list(fits = fits, build = rinla_build())
}, germany = germany, W = W)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-0a32e95"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood,
in the same after removing the constant that the official build’s BYM2
model omits (below), and the largest differences in the posterior means
and standard deviations of the fixed effects and of the hyperparameters,
in units of the forked build’s posterior standard deviations:

``` r
constant <- (n - 1) / 2 * log(2 * pi)
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
official_fits <- list(bym2 = fit, bym2_rw2 = fit_rw2)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "the same, without the constant" = unname(a$mlik[1, 1] - constant - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
colnames(differences) <- c("linear effect of smoking", "smooth effect of smoking")
knitr::kable(ifelse(abs(differences) >= 1, sprintf("%.0f", differences), sprintf("%.1e", differences)),
             align = "r")
```

|  | linear effect of smoking | smooth effect of smoking |
|:---|---:|---:|
| log marginal likelihood | 499 | 499 |
| the same, without the constant | 1.3e-05 | -6.1e-05 |
| fixed effects (sd) | 1.2e-02 | 2.7e-05 |
| hyperparameters (sd) | 5.3e-05 | 8.1e-05 |

Three fixes explain them:

- The official build’s log marginal likelihoods are higher by
  $(n - 1) \log(2\pi) / 2$, about 499 for these 544 districts: its
  normalising constant of the BYM2 model leaves out that term of the
  scaled structured effect, which every other intrinsic model includes
  ([R-INLA bug
  036](https://github.com/ecorecipes/r-inla/tree/fix/036-bym2-rw2diid-normalising-constant)).
  The constant does not change the posterior, but R-INLA’s optimiser
  compares values that include it, rounded differently, and so stops at
  a slightly different mode. That moves the posterior summaries by less
  than a ten-thousandth of a posterior standard deviation.
- The coefficient of the smoking index differs more, by about a
  hundredth of a posterior standard deviation. R-INLA’s variational
  Bayes correction of the means (van Niekerk and Rue 2024) adds
  `FLT_EPSILON` (about $1.2 \times 10^{-7}$) to its matrix in the units
  of the nodes’ variances, and the variance of a coefficient of a
  covariate on a scale of 0 to 100 is small, so the official build damps
  the correction of that coefficient ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)).
- The fix of the skewness correction of the hyperparameters’ standard
  deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
  changes only the last digits here.

## Summary

In this vignette we:

1.  Computed standardised mortality ratios of oral cavity cancer in the
    544 districts of Germany, and mapped them.
2.  Specified a Poisson model with a linear effect of smoking and a BYM2
    spatial effect with PC priors on its standard deviation and mixing
    parameter.
3.  Fitted it with `inla()`, and interpreted the effect of smoking, the
    standard deviation of the area effects and the proportion of their
    variance that is spatial.
4.  Mapped the area effects, the relative risks and the probabilities
    that the relative risks exceed 1.2, and showed how the model shrinks
    the SMRs.
5.  Replaced the linear effect of smoking with a second-order random
    walk, and compared the two models with DIC and WAIC.
6.  Refitted both models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-besag1974spatial" class="csl-entry">

Besag, Julian. 1974. “Spatial Interaction and the Statistical Analysis
of Lattice Systems.” *Journal of the Royal Statistical Society Series B:
Statistical Methodology* 36 (2): 192–225.
<https://doi.org/10.1111/j.2517-6161.1974.tb00999.x>.

</div>

<div id="ref-besag1991bayesian" class="csl-entry">

Besag, Julian, Jeremy York, and Annie Mollié. 1991. “Bayesian Image
Restoration, with Two Applications in Spatial Statistics.” *Annals of
the Institute of Statistical Mathematics* 43 (1): 1–20.
<https://doi.org/10.1007/BF00116466>.

</div>

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-knorrheld2000bayesiandetection" class="csl-entry">

Knorr-Held, Leonhard, and Günter Raßer. 2000. “Bayesian Detection of
Clusters and Discontinuities in Disease Maps.” *Biometrics* 56 (1):
13–21. <https://doi.org/10.1111/j.0006-341X.2000.00013.x>.

</div>

<div id="ref-lindgren2015bayesian" class="csl-entry">

Lindgren, Finn, and Håvard Rue. 2015. “Bayesian Spatial Modelling with
R-INLA.” *Journal of Statistical Software* 63 (19): 1–25.
<https://doi.org/10.18637/jss.v063.i19>.

</div>

<div id="ref-martins2013bayesian" class="csl-entry">

Martins, Thiago G., Daniel Simpson, Finn Lindgren, and Håvard Rue. 2013.
“Bayesian Computing with INLA: New Features.” *Computational Statistics
& Data Analysis* 67: 68–83.
<https://doi.org/10.1016/j.csda.2013.04.014>.

</div>

<div id="ref-moraga2019geospatial" class="csl-entry">

Moraga, Paula. 2019. *Geospatial Health Data: Modeling and Visualization
with R-INLA and Shiny*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429341823>.

</div>

<div id="ref-natario2003nonparametric" class="csl-entry">

Natário, Isabel, and Leonhard Knorr-Held. 2003. “Non-Parametric
Ecological Regression and Spatial Variation.” *Biometrical Journal* 45
(6): 670–88. <https://doi.org/10.1002/bimj.200390041>.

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

<div id="ref-pebesma2018simple" class="csl-entry">

Pebesma, Edzer. 2018. “Simple Features for R: Standardized Support for
Spatial Vector Data.” *The R Journal* 10 (1): 439–46.
<https://doi.org/10.32614/RJ-2018-009>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-richardson2004interpreting" class="csl-entry">

Richardson, Sylvia, Andrew Thomson, Nicky Best, and Paul Elliott. 2004.
“Interpreting Posterior Relative Risk Estimates in Disease-Mapping
Studies.” *Environmental Health Perspectives* 112 (9): 1016–25.
<https://doi.org/10.1289/ehp.6740>.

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

<div id="ref-sorbye2014scaling" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2014. “Scaling Intrinsic
Gaussian Markov Random Field Priors in Spatial Modelling.” *Spatial
Statistics* 8: 39–51. <https://doi.org/10.1016/j.spasta.2013.06.004>.

</div>

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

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

</div>
