# Areal and lattice models compared in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [The spatial effect](#the-spatial-effect)
- [Comparing areal models](#comparing-areal-models)
- [Predicting the censored tracts](#predicting-the-censored-tracts)
- [A regular lattice](#a-regular-lattice)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Data on areas, such as census tracts or the plots of a field trial, are
often more alike in neighbouring areas than in distant ones. A latent
Gaussian model takes this up with a random effect $u_i$ for each area
$i$, whose precision matrix $Q$ is built from the graph of neighbours:
with $n_i$ the number of neighbours of area $i$, $W$ the adjacency
matrix ($W_{ij} = 1$ if $i$ and $j$ are neighbours) and
$R = \operatorname{diag}(n_i) - W$ the graph’s Laplacian,

| Model | Precision of $u$ | R-INLA |
|:---|:---|:---|
| independent | $\tau I$ | `f(i, model = "iid")` |
| intrinsic CAR (Besag 1974) | $\tau R$ (improper, sum to zero) | `f(i, model = "besag", graph = W)` |
| proper CAR | $\tau (R + d I)$, $d > 0$ | `f(i, model = "besagproper", graph = W)` |
| Leroux (Leroux et al. 2000) | $\tau ((1 - \lambda) I + \lambda R)$, $0 \le \lambda < 1$ | `f(i, model = "generic1", Cmatrix = I - R)` |
| BYM (Besag et al. 1991) | intrinsic CAR plus independent effects | `f(i, model = "bym", graph = W)` |
| BYM2 (Riebler et al. 2016) | BYM with a scaled CAR, a precision and a mixing parameter | `f(i, model = "bym2", graph = W)` |
| RW2 on a lattice (Rue and Held 2005) | second differences in rows and columns | `f(i, model = "rw2d", nrow, ncol)` |
| Matérn on a lattice | a Gaussian Markov approximation to a Matérn field | `f(i, model = "matern2d", nrow, ncol)` |

Given its neighbours, the intrinsic CAR’s $u_i$ is normal with the mean
of their values and precision $\tau n_i$. The proper CAR adds $d$ to the
diagonal, which makes the field proper; Leroux’s model mixes independent
and CAR effects through $\lambda$; BYM adds independent effects to a
CAR, and BYM2 reparametrises the sum so that its precision $\tau$ is
that of the whole effect and $\phi$ the share of its variance that is
spatial (Riebler et al. 2016). The last two models are for regular
lattices.

The vignette follows Gómez-Rubio (2020, sec. 7.2), who compares these
models on the values of houses in the census tracts of Boston (Harrison
and Rubinfeld 1978; Gilley and Pace 1996), and Moraga (2023, ch. 9), who
fits the BYM2 model to the same data. For the regular lattice, it uses
the yields of wheat on the 500 plots of Mercer and Hall (1911), a
classic of spatial statistics (Cressie 1993). Both datasets come from
spData (Bivand et al. 2026). The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et
al. 2026, 2017; van Niekerk et al. 2023), in R (R Core Team 2026), with
figures drawn by ggplot2 (Wickham 2016) and sf (Pebesma 2018). The
[Julia vignette](../45_areal_models.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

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

The vignettes’ `export_data.R` writes spData’s corrected Boston housing
data: for each of the 506 census tracts, the median value of
owner-occupied houses in thousands of dollars of 1970 (`CMEDV`) and the
13 variables of the hedonic model of Harrison and Rubinfeld (1978), such
as the crime rate (`CRIM`), the concentration of nitric oxides (`NOX`),
the average number of rooms (`RM`) and the share of the population of
lower status (`LSTAT`); the tracts’ neighbours, two tracts being
neighbours if their boundaries share a point; and the tracts’
boundaries. Values were censored at 50, so that, as Gómez-Rubio (2020)
does, we set these 16 values missing and predict them. The response is
the log value, and the covariates are transformed as in the hedonic
model:

``` r
boston <- read.csv("../boston.csv")
edges <- read.csv("../boston_graph.csv")
n <- nrow(boston)
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(n, n))
boston$price <- ifelse(boston$CMEDV == 50, NA, log(boston$CMEDV))
boston$NOX2 <- boston$NOX^2
boston$RM2 <- boston$RM^2
boston$log_DIS <- log(boston$DIS)
boston$log_RAD <- log(boston$RAD)
boston$log_LSTAT <- log(boston$LSTAT)
c(tracts = n, neighbours = mean(rowSums(W)), censored = sum(is.na(boston$price)))
```

        tracts neighbours   censored 
    506.000000   5.750988  16.000000 

``` r
boundaries <- read.csv("../boston_map.csv")
tracts <- st_sfc(lapply(split(boundaries, boundaries$tract), function(b) {
    st_polygon(lapply(split(b, b$ring), function(r) cbind(r$x, r$y)))
}), crs = 4267)
tract_map <- function(values, title) {
    ggplot(st_sf(value = values, geometry = tracts)) +
        geom_sf(aes(fill = value), colour = "white", linewidth = 0.05) +
        scale_fill_viridis_c(name = title, na.value = "grey80") +
        theme_void()
}
tract_map(boston$price, "log value")
```

<div id="fig-prices">

![](45_areal_models_files/figure-commonmark/fig-prices-1.png)

Figure 1: Logarithm of the median value of owner-occupied houses in the
census tracts of Boston, in thousands of dollars of 1970; tracts with
the censored value 50 are grey.

</div>

Values are highest in the western suburbs and lowest in the centre and
along the harbour
(<a href="#fig-prices" class="quarto-xref">Figure 1</a>).

## The model

The log value of tract $i$ is

$$y_i = \mathbf{x}_i^\top \boldsymbol\beta + b_i + \varepsilon_i, \qquad \varepsilon_i \sim N(0, \sigma_\varepsilon^2),$$

with the hedonic model’s covariates $\mathbf{x}_i$ and, first, the BYM2
effect $b$ of Moraga (2023, ch. 9). Its precision has R-INLA’s default
PC prior with $P(\sigma_b > 1) = 0.01$ and its mixing parameter $\phi$
the PC prior with $P(\phi < 0.5) = 2/3$ (Riebler et al. 2016; Simpson et
al. 2017). The other models’ precisions, and that of the Gaussian noise,
get the same PC prior, $P(\sigma > 1) = 0.01$. R-INLA’s default for
them, a gamma prior with shape 1 and rate $5 \times 10^{-5}$, has its
mode, on the scale of the log precision, at a precision of
$2 \times 10^4$: where the data cannot tell the noise from a tract’s own
effect, as here, it drives the noise there, and the effects then
reproduce the data.

``` r
hedonic <- price ~ CRIM + ZN + INDUS + CHAS + NOX2 + RM2 + AGE + log_DIS + log_RAD + TAX + PTRATIO + B + log_LSTAT
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
```

## Fitting the model

``` r
fit_bym2 <- inla(update(hedonic, . ~ . + f(tract, model = "bym2", graph = W)), data = boston,
                 control.family = list(hyper = pc), control.compute = c(criteria, return.marginals.predictor = TRUE),
                 control.predictor = list(compute = TRUE))
summary(fit_bym2)
```

    Time used:
        Pre = 1.54, Running = 1.12, Post = 0.102, Total = 2.76 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept)  3.519 0.159      3.207    3.519      3.832  3.519   0
    CRIM        -0.007 0.001     -0.009   -0.007     -0.005 -0.007   0
    ZN           0.000 0.000     -0.001    0.000      0.001  0.000   0
    INDUS       -0.001 0.002     -0.005   -0.001      0.004 -0.001   0
    CHAS        -0.074 0.031     -0.134   -0.074     -0.013 -0.074   0
    NOX2        -0.189 0.135     -0.454   -0.189      0.075 -0.189   0
    RM2          0.010 0.001      0.008    0.010      0.012  0.010   0
    AGE         -0.001 0.000     -0.002   -0.001      0.000 -0.001   0
    log_DIS     -0.066 0.065     -0.194   -0.066      0.061 -0.066   0
    log_RAD      0.047 0.019      0.009    0.047      0.085  0.047   0
    TAX          0.000 0.000     -0.001    0.000      0.000  0.000   0
    PTRATIO     -0.014 0.005     -0.024   -0.014     -0.005 -0.014   0
    B            0.001 0.000      0.000    0.001      0.001  0.001   0
    log_LSTAT   -0.212 0.023     -0.258   -0.212     -0.167 -0.212   0

    Random effects:
      Name    Model
        tract BYM2 model

    Model hyperparameters:
                                                mean       sd 0.025quant 0.5quant
    Precision for the Gaussian observations 1.13e+04 6.36e+04    164.399 1937.314
    Precision for tract                     3.13e+01 3.70e+00     24.207   31.244
    Phi for tract                           8.95e-01 7.90e-02      0.679    0.917
                                            0.975quant    mode
    Precision for the Gaussian observations   7.67e+04 352.114
    Precision for tract                       3.87e+01  31.506
    Phi for tract                             9.79e-01   0.951

    Deviance Information Criterion (DIC) ...............: -1539.31
    Deviance Information Criterion (DIC, saturated) ....: 896.67
    Effective number of parameters .....................: 408.64

    Watanabe-Akaike information criterion (WAIC) ...: -1514.48
    Effective number of parameters .................: 380.71

    Marginal log-Likelihood:  435.80 
    CPO, PIT is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects

``` r
fit_bym2$summary.fixed[, 1:5]
```

                         mean           sd    0.025quant      0.5quant
    (Intercept)  3.5193766625 0.1592395392  3.2069072882  3.5194081326
    CRIM        -0.0066599560 0.0009603165 -0.0085456608 -0.0066593544
    ZN           0.0002806384 0.0004567118 -0.0006153633  0.0002806659
    INDUS       -0.0007605982 0.0022251623 -0.0051248977 -0.0007608487
    CHAS        -0.0736376471 0.0309679710 -0.1343841458 -0.0736389913
    NOX2        -0.1893941522 0.1347590196 -0.4535065710 -0.1894804446
    RM2          0.0100754639 0.0011257611  0.0078658766  0.0100758698
    AGE         -0.0013225679 0.0004730323 -0.0022503632 -0.0013226175
    log_DIS     -0.0662255026 0.0648516418 -0.1935102601 -0.0662157605
    log_RAD      0.0469085287 0.0193463791  0.0089534474  0.0469096588
    TAX         -0.0003846855 0.0001100571 -0.0006005317 -0.0003847028
    PTRATIO     -0.0144939408 0.0049675046 -0.0242391372 -0.0144937177
    B            0.0005815419 0.0001052748  0.0003749758  0.0005815589
    log_LSTAT   -0.2124049671 0.0231025402 -0.2577825984 -0.2123863453
                   0.975quant
    (Intercept)  3.8316613276
    CRIM        -0.0047777086
    ZN           0.0011764833
    INDUS        0.0036051375
    CHAS        -0.0128836826
    NOX2         0.0752142445
    RM2          0.0122827161
    AGE         -0.0003944939
    log_DIS      0.0610034205
    log_RAD      0.0848570887
    TAX         -0.0001687401
    PTRATIO     -0.0047500045
    B            0.0007880108
    log_LSTAT   -0.1671343931

Values fall with crime, the share of lower status residents (a 10%
increase of `LSTAT` lowers the value by about 2%), the pupil-teacher
ratio and the age of the houses, and rise with the number of rooms. The
coefficient of $\text{NOX}^2$, the effect of air pollution that Harrison
and Rubinfeld (1978) set out to measure, has a 95% credible interval
from $-0.45$ to $0.07$.

### Hyperparameters

``` r
fit_bym2$summary.hyperpar[, 1:5]
```

                                                    mean           sd  0.025quant
    Precision for the Gaussian observations 1.128681e+04 6.359722e+04 164.3990638
    Precision for tract                     3.130944e+01 3.696111e+00  24.2068634
    Phi for tract                           8.949897e-01 7.871728e-02   0.6788853
                                                0.5quant   0.975quant
    Precision for the Gaussian observations 1937.3143577 76725.863524
    Precision for tract                       31.2443997    38.698868
    Phi for tract                              0.9171857     0.979492

The BYM2 effect has a standard deviation of about $1/\sqrt{31} = 0.18$
on the log scale, and $\phi \approx 0.9$: most of its variance is
spatial. The precision of the Gaussian noise is poorly determined, with
a 95% credible interval from about 160 to tens of thousands: the noise
and the BYM2 effect’s unstructured part, both independent for each
tract, are hard to tell apart. Its posterior keeps the long tail of its
PC prior, under which the precision has no finite mean, so that its
posterior mean and standard deviation tell little.

### The spatial effect

The posterior means of the BYM2 effect show the part of the values that
the covariates do not explain
(<a href="#fig-bym2" class="quarto-xref">Figure 2</a>):

``` r
tract_map(fit_bym2$summary.random$tract$mean[1:n], "effect")
```

<div id="fig-bym2">

![](45_areal_models_files/figure-commonmark/fig-bym2-1.png)

Figure 2: Posterior means of the BYM2 effects of the tracts, on the
scale of the log value.

</div>

Tracts in the centre and along the harbour are worth less than their
covariates predict, and those west of the centre more.

## Comparing areal models

Gómez-Rubio (2020, sec. 7.2) compares independent effects, the intrinsic
and proper CAR models, Leroux’s model and BYM on these data. Leroux’s
model is a `generic1` model, whose precision is
$\tau (I - \frac{\beta}{\lambda_{\max}} C)$, with $\lambda_{\max}$ the
largest eigenvalue of $C$; with $C = I - R$, whose largest eigenvalue is
1, it is $\tau ((1 - \beta) I + \beta R)$, Leroux’s model with
$\lambda = \beta$ (Ugarte et al. 2014; Bivand et al. 2015). We add the
regression without an effect, and BYM2, and compare them by the log
marginal likelihood, DIC, WAIC and the log pseudo marginal likelihood
(LPML):

``` r
C <- Diagonal(n) - (Diagonal(x = rowSums(W)) - W)
spatial_fit <- function(effect) {
    inla(update(hedonic, effect), data = boston, control.family = list(hyper = pc), control.compute = criteria,
         control.predictor = list(compute = TRUE))
}
boston_fits <- list("no effect" = spatial_fit(. ~ .),
                    independent = spatial_fit(. ~ . + f(tract, model = "iid", hyper = pc)),
                    "intrinsic CAR" = spatial_fit(. ~ . + f(tract, model = "besag", graph = W, scale.model = TRUE,
                                                            hyper = pc)),
                    "proper CAR" = spatial_fit(. ~ . + f(tract, model = "besagproper", graph = W, hyper = pc)),
                    Leroux = spatial_fit(. ~ . + f(tract, model = "generic1", Cmatrix = C, hyper = pc)),
                    BYM = spatial_fit(. ~ . + f(tract, model = "bym", graph = W, scale.model = TRUE,
                                                hyper = list(prec.unstruct = pc$prec, prec.spatial = pc$prec))),
                    BYM2 = fit_bym2)
model_criteria <- function(fits) {
    t(sapply(fits, function(fit) {
        c("log marginal likelihood" = unname(fit$mlik[1, 1]), DIC = fit$dic$dic,
          "effective parameters" = fit$dic$p.eff, WAIC = fit$waic$waic,
          LPML = sum(log(fit$cpo$cpo), na.rm = TRUE))
    }))
}
knitr::kable(model_criteria(boston_fits), digits = 1)
```

|  | log marginal likelihood | DIC | effective parameters | WAIC | LPML |
|:---|---:|---:|---:|---:|---:|
| no effect | 47.9 | -324.3 | 15.0 | -317.1 | 158.3 |
| independent | 46.3 | -485.5 | 223.0 | -441.8 | 160.0 |
| intrinsic CAR | -26.2 | -1250.1 | 319.8 | -1206.2 | 363.6 |
| proper CAR | 168.0 | -1306.4 | 317.2 | -1254.6 | 370.6 |
| Leroux | 169.3 | -1250.1 | 329.5 | -1217.6 | 363.8 |
| BYM | 435.7 | -1654.9 | 279.0 | -1508.1 | 434.8 |
| BYM2 | 434.2 | -1539.3 | 408.6 | -1514.5 | 433.8 |

``` r
round(sapply(boston_fits, function(fit) fit$summary.fixed["NOX2", "mean"]), 3)
```

        no effect   independent intrinsic CAR    proper CAR        Leroux 
           -0.540        -0.540        -0.185        -0.192        -0.190 
              BYM          BYM2 
           -0.186        -0.189 

Independent effects add nothing to the regression: with a Gaussian
response, they are a second noise, and the two precisions share the same
posterior. Every spatial model improves on the regression by far, LPML
by 200 to 280. DIC, WAIC and LPML favour BYM and BYM2, the marginal
likelihood the proper CAR and Leroux’s model. The spatial models’ CPOs
are too large, though: with noise so small against the tracts’ own
effects, the compact CPO, which divides the predictor’s marginal by the
likelihood, is unreliable, and R-INLA does not flag it. The Julia
vignette flags these CPOs and takes the Gaussian approximation’s values
without the observation, which refits confirm: its LPMLs of the spatial
models are 326 to 332, those of the CAR models a little above BYM’s and
BYM2’s. The official build’s marginal likelihoods of BYM and BYM2 are
too large by about 464, through a constant that it leaves out (see the
section “Official and forked R-INLA”); corrected, they are about $-29$
and $-30$, close to the intrinsic CAR’s, so that all three models with
an intrinsic CAR have marginal likelihoods about 195 below those of the
proper models. With the spatial effects, the coefficient of
$\text{NOX}^2$ shrinks from $-0.54$ to about $-0.19$: pollution is
itself spatial, and part of its effect goes to the spatial effect, an
instance of spatial confounding (see the [spatial confounding
vignette](../../47_spatial_confounding/R/47_spatial_confounding.qmd)).

``` r
boston_fits[["proper CAR"]]$summary.hyperpar[, 1:5]
```

                                                    mean           sd   0.025quant
    Precision for the Gaussian observations 579.53799060 420.98348877 1.698473e+02
    Precision for tract                      14.92612898   2.10094374 1.099600e+01
    Diagonal for tract                        0.04615165   0.05288008 3.996665e-03
                                                0.5quant   0.975quant
    Precision for the Gaussian observations 464.13143275 1706.1108506
    Precision for tract                      14.85282196   19.2381756
    Diagonal for tract                        0.03009506    0.1849243

``` r
boston_fits$Leroux$summary.hyperpar[, 1:5]
```

                                                   mean           sd  0.025quant
    Precision for the Gaussian observations 560.2110578 404.07605100 167.5975686
    Precision for tract                      15.3147144   2.17081784  11.1628223
    Beta for tract                            0.9775438   0.03453901   0.8820664
                                               0.5quant   0.975quant
    Precision for the Gaussian observations 449.3763928 1642.2495543
    Precision for tract                      15.2691316   19.6513092
    Beta for tract                            0.9896746    0.9996071

The proper CAR’s $d$, about 0.05, and Leroux’s $\lambda$ (`Beta`), about
0.98, are close to the intrinsic CAR’s 0 and 1: the Gaussian noise takes
the unstructured variation, and leaves the spatial models little to add
to the intrinsic CAR.

## Predicting the censored tracts

The 16 censored tracts have missing responses, and so the posterior of
their linear predictor is a prediction of their log value from their
covariates and their neighbours. Under the BYM2 model:

``` r
censored <- which(is.na(boston$price))
lp <- fit_bym2$summary.linear.predictor[censored, ]
data.frame(tract = censored, mean = exp(lp$mean), lower = exp(lp[["0.025quant"]]), upper = exp(lp[["0.975quant"]]),
           above_50 = sapply(fit_bym2$marginals.linear.predictor[censored], function(m) 1 - inla.pmarginal(log(50), m)))
```

                  tract     mean    lower    upper     above_50
    Predictor.013    13 29.69433 23.43382 37.62726 2.324859e-07
    Predictor.014    14 27.26612 21.03539 35.31418 0.000000e+00
    Predictor.015    15 28.93767 22.31755 37.50707 1.121814e-05
    Predictor.016    16 20.00177 13.41447 29.81436 0.000000e+00
    Predictor.017    17 17.19660 13.61179 21.72008 0.000000e+00
    Predictor.312   312 45.32748 34.34705 59.84238 2.426281e-01
    Predictor.313   313 41.87495 33.35399 52.56552 6.248944e-02
    Predictor.314   314 42.51299 33.98480 53.17763 7.686102e-02
    Predictor.317   317 40.77836 33.09184 50.25683 2.768034e-02
    Predictor.337   337 41.08158 33.29519 50.68978 3.311217e-02
    Predictor.346   346 45.63027 37.72183 55.19706 1.712896e-01
    Predictor.355   355 48.71850 40.28815 58.91058 3.928921e-01
    Predictor.376   376 46.83381 38.20408 57.41285 2.626852e-01
    Predictor.408   408 46.82317 37.08623 59.09800 2.889417e-01
    Predictor.418   418 44.37097 35.82938 54.95594 1.354572e-01
    Predictor.434   434 40.96001 33.56547 49.98089 2.456835e-02

Eleven of the tracts are predicted in the 40s, with probabilities of up
to 0.4 that their mean value is above 50. Five, tracts 13 to 17, are
predicted at 17 to 30, far below the 50 recorded: values that the model
finds hard to believe.

## A regular lattice

On a regular lattice, the neighbours of a plot are its rows’ and
columns’ neighbours, and R-INLA has models of their own: a second-order
random walk in two dimensions (`rw2d`), and a Gaussian Markov
approximation to a Matérn field (`matern2d`), with a range in units of
plots (Rue and Held 2005). Both index the plots by columns, as
`inla.lattice2node` does, which `export_data.R` used to write the `node`
of each plot of the wheat trial of Mercer and Hall (1911): the grain
yields of 500 plots in 20 rows and 25 columns. The RW2 is scaled, and
the precisions have the same PC priors as above:

``` r
wheat <- read.csv("../wheat.csv")
summary(wheat$yield)
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
      2.730   3.638   3.940   3.949   4.270   5.160 

``` r
fit_wheat <- function(formula) {
    inla(formula, data = wheat, control.family = list(hyper = pc), control.compute = criteria,
         control.predictor = list(compute = TRUE))
}
wheat_fits <- list("no spatial effect" = fit_wheat(yield ~ 1),
                   "RW2 on the lattice" = fit_wheat(yield ~ 1 + f(node, model = "rw2d", nrow = 20, ncol = 25,
                                                                  scale.model = TRUE, hyper = pc)),
                   "Matern on the lattice" = fit_wheat(yield ~ 1 + f(node, model = "matern2d", nrow = 20, ncol = 25,
                                                                     hyper = pc)))
knitr::kable(model_criteria(wheat_fits), digits = 1)
```

|  | log marginal likelihood | DIC | effective parameters | WAIC | LPML |
|:---|---:|---:|---:|---:|---:|
| no spatial effect | -325.3 | 641.6 | 2.0 | 641.5 | -320.8 |
| RW2 on the lattice | -1212.0 | 478.4 | 66.6 | 482.9 | -243.6 |
| Matern on the lattice | -258.1 | 38.2 | 340.2 | 40.2 | -191.2 |

``` r
wheat_fits[["Matern on the lattice"]]$summary.hyperpar[, 1:5]
```

                                                 mean         sd 0.025quant
    Precision for the Gaussian observations 47.493657 35.0576278  14.136964
    Precision for node                       5.883721  0.8278421   4.327322
    Range for node                           2.369832  0.4018065   1.637707
                                             0.5quant 0.975quant
    Precision for the Gaussian observations 37.766640 141.476953
    Precision for node                       5.857920   7.571999
    Range for node                           2.349321   3.212974

The Matérn model has much the best DIC, WAIC and LPML: its field, with a
range of about 2.4 plots and a standard deviation of
$1/\sqrt{5.9} = 0.41$, takes most of the variation between plots, and
leaves noise with a standard deviation of about $1/\sqrt{38} = 0.16$
(posterior median). The RW2, a smooth surface, takes only the trends
across the field. Its marginal likelihood is not comparable with the
others’: its prior is flat along the planes, two directions of which its
sum-to-zero constraint leaves free, and the marginal likelihood of a
model with an improper prior is defined only up to a constant.

``` r
effect <- function(fit) fit$summary.random$node$mean[wheat$node]
fields <- rbind(data.frame(wheat[, c("row", "column")], panel = "yield", value = wheat$yield - mean(wheat$yield)),
                data.frame(wheat[, c("row", "column")], panel = "RW2", value = effect(wheat_fits[[2]])),
                data.frame(wheat[, c("row", "column")], panel = "Matern", value = effect(wheat_fits[[3]])))
fields$panel <- factor(fields$panel, levels = c("yield", "RW2", "Matern"),
                       labels = c("yield minus its mean", "RW2 effect", "Matern effect"))
ggplot(fields, aes(column, row, fill = value)) +
    geom_tile() +
    scale_fill_viridis_c(name = NULL) +
    facet_wrap(~panel) +
    coord_equal() +
    theme_void()
```

<div id="fig-wheat">

![](45_areal_models_files/figure-commonmark/fig-wheat-1.png)

Figure 3: Yields of wheat on the 500 plots, minus their mean, and the
posterior means of the spatial effects of the RW2 and Matern models.

</div>

The field of the Matérn model follows the yields closely, with bands of
high yield along some columns, while the RW2’s surface keeps only the
broad pattern: lower yields on one side of the field
(<a href="#fig-wheat" class="quarto-xref">Figure 3</a>).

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
official_fits <- c(setNames(boston_fits, c("none", "iid", "besag", "besagproper", "leroux", "bym", "bym2")),
                   setNames(wheat_fits, c("wheat_none", "wheat_rw2d", "wheat_matern2d")))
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
forked <- with_rinla_fork(function(boston, wheat, W, C, hedonic, pc, criteria) {
    library(Matrix)
    environment(hedonic) <- environment()
    fit <- function(formula, data) {
        inla(formula, data = data, control.family = list(hyper = pc), control.compute = criteria,
             control.predictor = list(compute = TRUE))
    }
    spatial_fit <- function(effect) fit(update(hedonic, effect), boston)
    fits <- list(none = spatial_fit(. ~ .),
                 iid = spatial_fit(. ~ . + f(tract, model = "iid", hyper = pc)),
                 besag = spatial_fit(. ~ . + f(tract, model = "besag", graph = W, scale.model = TRUE, hyper = pc)),
                 besagproper = spatial_fit(. ~ . + f(tract, model = "besagproper", graph = W, hyper = pc)),
                 leroux = spatial_fit(. ~ . + f(tract, model = "generic1", Cmatrix = C, hyper = pc)),
                 bym = spatial_fit(. ~ . + f(tract, model = "bym", graph = W, scale.model = TRUE,
                                             hyper = list(prec.unstruct = pc$prec, prec.spatial = pc$prec))),
                 bym2 = spatial_fit(. ~ . + f(tract, model = "bym2", graph = W)),
                 wheat_none = fit(yield ~ 1, wheat),
                 wheat_rw2d = fit(yield ~ 1 + f(node, model = "rw2d", nrow = 20, ncol = 25, scale.model = TRUE,
                                                hyper = pc), wheat),
                 wheat_matern2d = fit(yield ~ 1 + f(node, model = "matern2d", nrow = 20, ncol = 25, hyper = pc),
                                      wheat))
    list(fits = fits, build = rinla_build())
}, boston = boston, wheat = wheat, W = W, C = C, hedonic = hedonic, pc = pc, criteria = criteria)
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
| none | -7.1e-06 | 3.4e-07 | 1.6e-07 |
| iid | -1.3e-02 | 2.9e-04 | 1.8e-02 |
| besag | 2.5e-04 | 2.7e-05 | 1.4e-03 |
| besagproper | -1.8e-02 | 1.4e-02 | 1.9e-01 |
| leroux | -2.8e-04 | 3.2e-04 | 4.9e-04 |
| bym | 4.6e+02 | 1.8e-04 | 4.6e-02 |
| bym2 | 4.6e+02 | 3.1e-04 | 8.7e-01 |
| wheat_none | -1.3e-05 | 4.3e-07 | 2.0e-07 |
| wheat_rw2d | 5.5e-05 | 7.1e-06 | 2.7e-04 |
| wheat_matern2d | 8.7e-04 | 1.9e-04 | 8.8e-03 |

The fits without spatial effects agree to within $2 \times 10^{-5}$. The
other differences have known causes, which fits with the forked program
without its latest fixes show:

- Their log marginal likelihoods are too large by about 464 in the
  official build, which leaves part of the Gaussian normalising constant
  out of both models: for BYM, it counts $\log(1/\sqrt{2\pi})$ for
  $n/2 + (n - 1)/2$ nodes instead of the model’s $2n - 1$ dimensions
  ([R-INLA bug
  035](https://github.com/ecorecipes/r-inla/tree/fix/035-bym-generic2-normalising-constant)),
  and for BYM2 it leaves out $(n - 1)\log(2\pi)/2$, 464.06 here, the
  difference to two decimals ([R-INLA bug
  036](https://github.com/ecorecipes/r-inla/tree/fix/036-bym2-rw2diid-normalising-constant)).
- The constant does not change the posterior, but R-INLA’s optimiser
  compares values that include it, rounded differently, and so stops at
  a slightly different mode. That moves the summaries of BYM’s
  hyperparameters by 0.04 posterior standard deviations, and BYM2’s by
  0.22.
- The fix of the log posterior of the hyperparameters for all-Gaussian
  data, which R-INLA took from an expansion of the likelihood whose
  terms cancel ([R-INLA bug
  131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
  explains the rest, up to 0.04 in the log marginal likelihoods. It
  moves the point where the search for the mode stops, and with it the
  summaries of the hyperparameters: by up to 0.02 posterior standard
  deviations in most models, 0.19 in the proper CAR’s $d$, and 0.84 in
  BYM2’s noise precision, whose posterior mean and standard deviation
  are infinite in theory (see above), and depend on how far the
  integration reaches.

## Summary

In this vignette we:

1.  Fitted a hedonic regression of house values in Boston’s census
    tracts with a BYM2 spatial effect, mapped the effect, and predicted
    the values of the censored tracts.
2.  Compared independent, intrinsic and proper CAR, Leroux, BYM and BYM2
    effects by the marginal likelihood, DIC, WAIC and LPML, with PC
    priors on all the precisions.
3.  Saw the coefficient of air pollution shrink once a spatial effect is
    added.
4.  Fitted second-order random walk and Matérn models on the regular
    lattice of a field trial.
5.  Compared the fits with R-INLA’s official and forked builds.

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

<div id="ref-bivand2015spatial" class="csl-entry">

Bivand, Roger S., Virgilio Gómez-Rubio, and Håvard Rue. 2015. “Spatial
Data Analysis with R - INLA with Some Extensions.” *Journal of
Statistical Software* 63 (20): 1–31.
<https://doi.org/10.18637/jss.v063.i20>.

</div>

<div id="ref-bivand2026spdata" class="csl-entry">

Bivand, Roger, Jakub Nowosad, and Robin Lovelace. 2026. *spData:
Datasets for Spatial Analysis*.
<https://CRAN.R-project.org/package=spData>.

</div>

<div id="ref-cressie1993statistics" class="csl-entry">

Cressie, Noel A. C. 1993. *Statistics for Spatial Data*. Wiley.
<https://doi.org/10.1002/9781119115151>.

</div>

<div id="ref-gilley1996harrison" class="csl-entry">

Gilley, Otis W., and R.Kelley Pace. 1996. “On the Harrison and Rubinfeld
Data.” *Journal of Environmental Economics and Management* 31 (3):
403–5. <https://doi.org/10.1006/jeem.1996.0052>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-harrison1978hedonic" class="csl-entry">

Harrison, David, and Daniel L Rubinfeld. 1978. “Hedonic Housing Prices
and the Demand for Clean Air.” *Journal of Environmental Economics and
Management* 5 (1): 81–102.
<https://doi.org/10.1016/0095-0696(78)90006-2>.

</div>

<div id="ref-leroux2000estimation" class="csl-entry">

Leroux, Brian G., Xingye Lei, and Norman Breslow. 2000. “Estimation of
Disease Rates in Small Areas: A New Mixed Model for Spatial Dependence.”
In *Statistical Models in Epidemiology, the Environment, and Clinical
Trials*, edited by M. Elizabeth Halloran and Donald Berry. The IMA
Volumes in Mathematics and Its Applications. Springer New York.
<https://doi.org/10.1007/978-1-4612-1284-3_4>.

</div>

<div id="ref-mercer1911experimental" class="csl-entry">

Mercer, W. B., and A. D. Hall. 1911. “The Experimental Error of Field
Trials.” *The Journal of Agricultural Science* 4 (2): 107–32.
<https://doi.org/10.1017/S002185960000160X>.

</div>

<div id="ref-moraga2023spatial" class="csl-entry">

Moraga, Paula. 2023. *Spatial Statistics for Data Science: Theory and
Practice with R*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781032641522>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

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

<div id="ref-ugarte2014fitting" class="csl-entry">

Ugarte, María Dolores, Aritz Adin, Tomas Goicoa, and Ana Fernandez
Militino. 2014. “On Fitting Spatio-Temporal Disease Mapping Models Using
Approximate Bayesian Inference.” *Statistical Methods in Medical
Research* 23 (6): 507–30. <https://doi.org/10.1177/0962280214527528>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
