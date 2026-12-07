# Longitudinal models for non-Gaussian markers with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Random effects](#random-effects)
- [Zero-inflated counts](#zero-inflated-counts)
- [Semicontinuous markers: the two-part
  model](#semicontinuous-markers-the-two-part-model)
- [A marker below a limit of
  detection](#a-marker-below-a-limit-of-detection)
- [An ordinal marker](#an-ordinal-marker)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **longitudinal marker** is a quantity measured repeatedly on the same
subjects: a blood test at each visit, a symptom score, the size of a
tumour. Measurements of one subject are alike, and a **mixed model**
describes them by the subject’s random effects $\mathbf{b}_i$, which
shift the subject’s trajectory away from the population’s (Laird and
Ware 1982). Many markers are not Gaussian: counts, binary outcomes,
zeros mixed with positive values, values below a limit of detection,
ordered categories. A **generalised linear mixed model** links the mean
of the marker of subject $i$ at time $t$ to a linear predictor,

$$g\left(\mathrm{E}[Y_i(t) \mid \mathbf{b}_i]\right) = \eta_i(t) =
\mathbf{x}_i(t)^\top \boldsymbol\beta + \mathbf{z}_i(t)^\top \mathbf{b}_i, \qquad
\mathbf{b}_i \sim N(\mathbf{0}, \boldsymbol\Sigma),$$

with a link function $g$ and a likelihood suited to the marker. The
random effects of several markers of a subject can be correlated, which
links the markers. All of these are latent Gaussian models, which INLA
fits as easily as a linear mixed model.

| Marker | Model | R-INLA’s family |
|:---|:---|:---|
| Gaussian, count and binary, together | three GLMMs with correlated random intercepts | `gaussian`, `poisson`, `binomial` |
| count with excess zeros | zero-inflated (hurdle) Poisson | `zeroinflatedpoisson0` |
| zero or positive | two-part model: binary and log-normal parts, correlated | `binomial`, `lognormal` |
| positive, censored below a limit | left-censored log-normal (Tobit) | `lognormalsurv` |
| ordered categories | proportional odds | `pom` |

The vignette follows chapter 3 of Rustand, van Niekerk, et al. (2026,
secs 3.4–3.8), whose models INLAjoint fits (Rustand, van Niekerk,
Krainski, Rue, and Proust-Lima 2024; Rustand, van Niekerk, Krainski, and
Rue 2024; Rustand, Teixeira Krainski, et al. 2026), on data simulated as
in the book. The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026;
van Niekerk et al. 2023) and R (R Core Team 2026), through INLAjoint’s
`joint()`, with figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../42_longitudinal_markers.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl (Frost 2026) in Julia (Bezanson
et al. 2017), whose `JointModel` builds the model that INLAjoint builds.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(INLAjoint)
```

    Package 'INLAjoint' version 26.6.2
    Type 'citation("INLAjoint")' for citing this R package in publications.

``` r
library(ggplot2)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. A tuning
step at start-up is timed even so; rarely, it changes the last digits of
a fit with many likelihood terms. TAUCS also avoids the expired
evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

INLAjoint’s `joint()` switches the internal optimisations back on for
its fits (its `control.compute` has `internal.opt = TRUE`), so the
models are fitted through a small function that builds INLAjoint’s model
with `run = FALSE`, switches them off, and fits it with `joint.run()`;
it takes `joint()`’s arguments:

``` r
joint_fit <- function(...) {
    model <- joint(..., run = FALSE)
    model$.args$control.compute$internal.opt <- FALSE
    joint.run(model)
}
```

## Data

`generate_data.jl` simulates the markers, as Rustand, van Niekerk, et
al. (2026, ch. 3) do, and writes them to a CSV file that both vignettes
read:

``` r
markers <- read.csv("../markers.csv")
head(markers)
```

      id time trt y_gauss y_count y_binary y_zip positive  level y_cens censored
    1  1    0   1  1.1006       0        1     1        1 0.5647 0.0770        1
    2  1    1   1 -1.0113       0        0     0        0     NA 0.3403        0
    3  1    2   1 -0.2874       0        1     1        1 0.7808 0.8611        0
    4  1    3   1  0.2027       3        1     1        0     NA 0.5183        0
    5  1    4   1 -0.2663       3        1     1        1 0.1089 0.0770        1
    6  1    5   1 -0.8102       0        0     0        1 0.4987 1.7481        0
      y_ord
    1     5
    2     3
    3     5
    4     1
    5     1
    6     1

The 200 subjects are measured at times 0, 1, …, 5, and half of them are
treated (`trt` = 1). Each marker has its own random intercepts, and, but
for the ordinal marker and the semicontinuous marker’s binary part, the
fixed effects of the book’s linear mixed model,
$2 - t - 2\,\text{trt} + \text{trt}\, t$, on the scale of its linear
predictor: the untreated decline, the treated start lower and stay
level.

| Column | Marker |
|:---|:---|
| `y_gauss`, `y_count`, `y_binary` | Gaussian (residual sd 1), Poisson and Bernoulli markers, whose random intercepts have sds 1, 0.5 and 0.5 and correlations 0.8, −0.5 and −0.3 |
| `y_zip` | a count that is 0 with probability 0.4, and otherwise zero-truncated Poisson |
| `positive`, `level` | whether a semicontinuous marker is positive (log odds $-1 - t + 0.5\,\text{trt} + \text{trt}\,t$), and its value when it is (log-normal, residual sd 1); the two parts’ random intercepts have sds 1 and 0.5 and correlation 0.8 |
| `y_cens`, `censored` | a log-normal marker (residual sd 1) left-censored at its 10% quantile: `censored` = 1 where it was below that limit of detection, and `y_cens` holds the limit |
| `y_ord` | an ordinal marker in five classes, of proportional odds with linear predictor $0.1\,t + \text{trt}$ and cut-points 0.25, 0.75, 1.25 and 1.75 |

The random intercepts of the zero-inflated and the censored markers have
sd 0.5, and the ordinal marker’s 1.

``` r
some <- markers[markers$id <= 20, ]
ggplot(some, aes(time, y_count, group = id, colour = factor(trt))) +
    geom_line(alpha = 0.6) + geom_point(size = 0.8) +
    labs(x = "time", y = "count", colour = "trt") +
    theme_minimal()
```

<div id="fig-counts">

![](42_longitudinal_markers_files/figure-commonmark/fig-counts-1.svg)

Figure 1: The count marker of 20 subjects, by treatment group.

</div>

## The model

Each marker has the linear predictor of the book’s model, a random
intercept $b_i$ of the subject added to the fixed effects of time,
treatment and their interaction,

$$\eta_i(t) = \beta_0 + b_i + \beta_1 t + \beta_2\, \text{trt}_i + \beta_3\, \text{trt}_i\, t,$$

and the first model links three markers, Gaussian, Poisson (log link)
and Bernoulli (logit link), through their random intercepts
$(b_{1i}, b_{2i}, b_{3i}) \sim N(\mathbf{0}, \boldsymbol\Sigma)$ with an
unstructured $3 \times 3$ covariance $\boldsymbol\Sigma$ (Rustand, van
Niekerk, et al. 2026, sec. 3.4). The priors are INLAjoint’s defaults:
$N(0, 100)$ for the fixed effects, and an inverse Wishart prior for
$\boldsymbol\Sigma$, R-INLA’s `iidkd` model, which parameterises
$\boldsymbol\Sigma^{-1}$ by its Cholesky factor (Rustand, van Niekerk,
et al. 2026, sec. 3.10).

INLAjoint’s `joint()` takes the markers’ formulas in lme4’s notation,
with `(1 | id)` for a random intercept of the subject, and builds the
model that R-INLA fits, with one likelihood per marker; `corLong = TRUE`
correlates the random effects of different markers.

## Fitting the model

``` r
M_multi <- joint_fit(formLong = list(y_gauss ~ time * trt + (1 | id), y_count ~ time * trt + (1 | id),
                                     y_binary ~ time * trt + (1 | id)),
                     family = c("gaussian", "poisson", "binomial"), corLong = TRUE,
                     dataLong = markers, id = "id", timeVar = "time")
```

    Prepare model...

    ...done!

    Fit model...

    ...done!

## Results

### Fixed effects

R-INLA’s summaries of the fixed effects name them by their marker, `_L1`
to `_L3`:

``` r
M_multi$summary.fixed[, 1:5]
```

                        mean         sd 0.025quant   0.5quant 0.975quant
    Intercept_L1   2.0452372 0.13310105  1.7840835  2.0452393  2.3063791
    time_L1       -1.0308250 0.02422769 -1.0783435 -1.0308250 -0.9833059
    trt_L1        -1.9535762 0.18368898 -2.3139703 -1.9535792 -1.5931650
    time.X.trt_L1  0.9988914 0.03343709  0.9333095  0.9988915  1.0644726
    Intercept_L2   2.0403529 0.06577404  1.9102363  2.0407060  2.1684512
    time_L2       -1.0013397 0.02984860 -1.0598699 -1.0013397 -0.9428096
    trt_L2        -2.1765701 0.10914072 -2.3909807 -2.1764693 -1.9627376
    time.X.trt_L2  1.0647974 0.03680379  0.9926288  1.0647974  1.1369660
    Intercept_L3   2.2129781 0.22454084  1.7748399  2.2121850  2.6556610
    time_L3       -1.1221179 0.08660417 -1.2925128 -1.1219237 -0.9528315
    trt_L3        -2.1706756 0.27452712 -2.7116538 -2.1697997 -1.6347187
    time.X.trt_L3  1.0775413 0.09874492  0.8843716  1.0773753  1.2716588

The true values are 2, −1, −2 and 1 in every marker, and the posteriors
are centred close to them. The binary marker, which carries the least
information, has the widest: its intercept’s posterior sd is 0.22,
against the Gaussian marker’s 0.13 and the Poisson marker’s 0.07.

### Random effects

R-INLA’s hyperparameters are the precision of the Gaussian marker’s
errors and the six parameters of the Cholesky factor of
$\boldsymbol\Sigma^{-1}$, which are not interpretable as they stand:

``` r
M_multi$summary.hyperpar[, 1:5]
```

                                                  mean         sd  0.025quant
    Precision for the Gaussian observations  1.0279652 0.04588705  0.94067093
    Theta1 for IDIntercept_L1                0.5099478 0.11071516  0.29841389
    Theta2 for IDIntercept_L1                0.6540109 0.07636839  0.50609328
    Theta3 for IDIntercept_L1                0.4107499 0.14882818  0.12942327
    Theta4 for IDIntercept_L1               -2.2563266 0.35881013 -2.97626812
    Theta5 for IDIntercept_L1                0.9184476 0.33924615  0.28590314
    Theta6 for IDIntercept_L1                0.4341954 0.23942114 -0.01241598
                                              0.5quant 0.975quant
    Precision for the Gaussian observations  1.0269140  1.1213080
    Theta1 for IDIntercept_L1                0.5078173  0.7342146
    Theta2 for IDIntercept_L1                0.6531905  0.8067777
    Theta3 for IDIntercept_L1                0.4069467  0.7149862
    Theta4 for IDIntercept_L1               -2.2517606 -1.5635020
    Theta5 for IDIntercept_L1                0.9071946  1.6196193
    Theta6 for IDIntercept_L1                0.4263101  0.9288720

Draws of the hyperparameters give draws of $\boldsymbol\Sigma$, and
hence of the standard deviations and correlations of the random
intercepts. INLAjoint’s `summary()` shows their summaries, from 10,000
draws:

``` r
set.seed(1)
summary(M_multi, sdcor = TRUE)
```

    Longitudinal outcome (L1, gaussian)
                      mean     sd 0.025quant 0.5quant 0.975quant
    Intercept_L1    2.0452 0.1331     1.7841   2.0452     2.3064
    time_L1        -1.0308 0.0242    -1.0783  -1.0308    -0.9833
    trt_L1         -1.9536 0.1837    -2.3140  -1.9536    -1.5932
    time:trt_L1     0.9989 0.0334     0.9333   0.9989     1.0645
    Res. err. (sd)  0.9870 0.0218     0.9449   0.9868     1.0305

    Longitudinal outcome (L2, poisson)
                    mean     sd 0.025quant 0.5quant 0.975quant
    Intercept_L2  2.0404 0.0658     1.9102   2.0407     2.1685
    time_L2      -1.0013 0.0298    -1.0599  -1.0013    -0.9428
    trt_L2       -2.1766 0.1091    -2.3910  -2.1765    -1.9627
    time:trt_L2   1.0648 0.0368     0.9926   1.0648     1.1370

    Longitudinal outcome (L3, binomial)
                    mean     sd 0.025quant 0.5quant 0.975quant
    Intercept_L3  2.2130 0.2245     1.7748   2.2122     2.6557
    time_L3      -1.1221 0.0866    -1.2925  -1.1219    -0.9528
    trt_L3       -2.1707 0.2745    -2.7117  -2.1698    -1.6347
    time:trt_L3   1.0775 0.0987     0.8844   1.0774     1.2717

    Random effects standard deviation / correlation
                                 mean     sd 0.025quant 0.5quant 0.975quant
    Intercept_L1               1.0756 0.0629     0.9590   1.0732     1.2064
    Intercept_L2               0.5433 0.0379     0.4708   0.5424     0.6190
    Intercept_L3               0.6586 0.0973     0.4856   0.6542     0.8572
    Intercept_L1:Intercept_L2  0.7600 0.0463     0.6588   0.7647     0.8388
    Intercept_L1:Intercept_L3 -0.5042 0.1123    -0.6950  -0.5146    -0.2440
    Intercept_L2:Intercept_L3 -0.2688 0.1287    -0.4980  -0.2802     0.0093

    log marginal-likelihood (integration)    log marginal-likelihood (Gaussian) 
                                -4262.571                             -4257.699 

    Deviance Information Criterion:  8046.087
    Widely applicable Bayesian information criterion:  8051.421
    Computation time: 22.83 seconds

The standard deviations, 1.08, 0.54 and 0.66, and the correlations,
0.76, −0.50 and −0.27, are close to their true values (1, 0.5 and 0.5;
0.8, −0.5 and −0.3); the binary marker’s random intercept is the least
well determined.

## Zero-inflated counts

A count with more zeros than a Poisson distribution allows is a mixture
of structural zeros, with probability $\pi$, and counts from a
distribution (Lambert 1992). In R-INLA’s `zeroinflatedpoisson0`, the
counts are from a zero-truncated Poisson distribution, so that every
zero is structural, a hurdle model (Rustand, van Niekerk, et al. 2026,
sec. 3.5):

$$P(Y_i(t) = 0) = \pi, \qquad
P(Y_i(t) = y) = (1 - \pi) \frac{\lambda_i(t)^y e^{-\lambda_i(t)}}{y!\,(1 - e^{-\lambda_i(t)})}, \quad y > 0,$$

with $\log \lambda_i(t) = \eta_i(t)$:

``` r
M_zip <- joint_fit(formLong = y_zip ~ time * trt + (1 | id), family = "zeroinflatedpoisson0",
                   dataLong = markers, id = "id", timeVar = "time")
```

    Prepare model...

    ...done!

    Fit model...

    ...done!

``` r
M_zip$summary.fixed[, 1:5]
```

                        mean         sd 0.025quant   0.5quant 0.975quant
    Intercept_L1   1.8673067 0.07914267  1.7095130  1.8681648  2.0201971
    time_L1       -0.9911901 0.05253902 -1.0942431 -0.9911805 -0.8881918
    trt_L1        -1.8057359 0.13565574 -2.0723715 -1.8055588 -1.5401130
    time.X.trt_L1  1.0202342 0.06139522  0.8998704  1.0202245  1.1406532

``` r
M_zip$summary.hyperpar[, 1:5]
```

                                                                mean         sd
    zero-probability parameter for zero-inflated poisson_0 0.3915953 0.01407543
    Precision for IDIntercept_L1                           4.0768092 0.81238630
                                                           0.025quant  0.5quant
    zero-probability parameter for zero-inflated poisson_0  0.3641153 0.3915177
    Precision for IDIntercept_L1                            2.7211186 3.9948438
                                                           0.975quant
    zero-probability parameter for zero-inflated poisson_0  0.4195209
    Precision for IDIntercept_L1                            5.9065585

The probability of a structural zero is estimated at 0.39 (true value
0.4), the random intercepts’ precision at 4.1 (true value 4, a standard
deviation of 0.5), and the fixed effects are close to theirs.

## Semicontinuous markers: the two-part model

A **semicontinuous** marker is zero or positive: the size of a tumour
that may disappear, a cost, a consumption. The **two-part model** (Olsen
and Schafer 2001) models the probability that the marker is positive
with a logistic mixed model, and its value when positive with a
log-normal one, and correlates the two parts’ random effects (Rustand,
van Niekerk, et al. 2026, sec. 3.6):

$$\operatorname{logit} P(Y_i(t) > 0) = \mathbf{x}_i(t)^\top \boldsymbol\alpha + a_i, \qquad
\mathrm{E}[\log Y_i(t) \mid Y_i(t) > 0] = \mathbf{x}_i(t)^\top \boldsymbol\beta + c_i,$$

with $(a_i, c_i)$ bivariate normal. The binary part is the column
`positive`, and the log-normal part the column `level`, missing where
the marker is zero:

``` r
M_tpm <- joint_fit(formLong = list(positive ~ time * trt + (1 | id), level ~ time * trt + (1 | id)),
                   family = c("binomial", "lognormal"), corLong = TRUE,
                   dataLong = markers, id = "id", timeVar = "time")
```

    Prepare model...

    ...done!

    Fit model...

    ...done!

``` r
M_tpm$summary.fixed[, 1:5]
```

                        mean        sd 0.025quant   0.5quant 0.975quant
    Intercept_L1  -1.1484039 0.2509831 -1.6480408 -1.1459579 -0.6627737
    time_L1       -1.1152606 0.1609002 -1.4327998 -1.1145729 -0.8016377
    trt_L1         0.6999760 0.3128785  0.0908911  0.6982140  1.3191848
    time.X.trt_L1  1.0940358 0.1686532  0.7651086  1.0933851  1.4266705
    Intercept_L2   1.9312508 0.2235275  1.4878298  1.9329707  2.3649698
    time_L2       -0.8380289 0.1653315 -1.1625597 -0.8379920 -0.5137081
    trt_L2        -1.8581070 0.2424304 -2.3317116 -1.8588777 -1.3801099
    time.X.trt_L2  0.8308821 0.1692965  0.4987515  0.8308552  1.1631660

``` r
set.seed(1)
summary(M_tpm, sdcor = TRUE)
```

    Longitudinal outcome (L1, binomial)
                    mean     sd 0.025quant 0.5quant 0.975quant
    Intercept_L1 -1.1484 0.2510    -1.6480  -1.1460    -0.6628
    time_L1      -1.1153 0.1609    -1.4328  -1.1146    -0.8016
    trt_L1        0.7000 0.3129     0.0909   0.6982     1.3192
    time:trt_L1   1.0940 0.1687     0.7651   1.0934     1.4267

    Longitudinal outcome (L2, lognormal)
                      mean     sd 0.025quant 0.5quant 0.975quant
    Intercept_L2    1.9313 0.2235     1.4878   1.9330     2.3650
    time_L2        -0.8380 0.1653    -1.1626  -0.8380    -0.5137
    trt_L2         -1.8581 0.2424    -2.3317  -1.8589    -1.3801
    time:trt_L2     0.8309 0.1693     0.4988   0.8309     1.1632
    Res. err. (sd)  0.9633 0.0460     0.8771   0.9619     1.0578

    Random effects standard deviation / correlation
                                mean     sd 0.025quant 0.5quant 0.975quant
    Intercept_L1              1.1553 0.1543     0.8893   1.1410     1.4861
    Intercept_L2              0.5304 0.0833     0.3841   0.5238     0.7059
    Intercept_L1:Intercept_L2 0.5270 0.1718     0.1403   0.5506     0.8055

    log marginal-likelihood (integration)    log marginal-likelihood (Gaussian) 
                                -1156.964                             -1154.771 

    Deviance Information Criterion:  2169.298
    Widely applicable Bayesian information criterion:  2167.99
    Computation time: 7.93 seconds

The binary part’s coefficients are close to the true −1, −1, 0.5 and 1,
and the log-normal part’s to 2, −1, −2 and 1, given their uncertainty: a
quarter of the measurements are positive, so the log-normal part has few
data. The two random intercepts are positively correlated, 0.53, with a
wide 95% interval, from 0.14 to 0.81, that contains the simulated 0.8.
The two parts describe different aspects: the odds that the marker is
positive, and its level when it is. Their product,
$P(Y > 0)\, \mathrm{E}[Y \mid Y > 0]$, is the marker’s mean.

## A marker below a limit of detection

A measurement below an assay’s limit of detection is known only to be
below it: it is **left-censored**. A Tobit model (Tobin 1958) keeps such
measurements, with the probability of being below the limit in place of
the density. R-INLA’s survival families take censored responses,
`inla.surv(y, event)` with `event` = 2 for left censoring, so the
log-normal marker censored at the limit is the family `lognormalsurv`.
INLAjoint has no such option, so, as Rustand, van Niekerk, et al. (2026,
sec. 3.7) do, we build the model with `run = FALSE`, change its family
and response (and switch the internal optimisations off, as
`joint_fit()` does), and fit it with `joint.run()`:

``` r
M_lc0 <- joint(formLong = y_cens ~ time * trt + (1 | id), family = "lognormal",
               dataLong = markers, id = "id", timeVar = "time", run = FALSE)
```

    Prepare model...

    ...done!

``` r
M_lc0$.args$family <- "lognormalsurv"
M_lc0$.args$data$Yjoint <- inla.surv(markers$y_cens, ifelse(markers$censored == 1, 2, 1))
M_lc0$.args$control.compute$internal.opt <- FALSE
M_lc <- joint.run(M_lc0)
```

    Fit model...
    ...done!

``` r
M_lc$summary.fixed[, 1:5]
```

                       mean         sd 0.025quant   0.5quant 0.975quant
    Intercept_L1   1.859022 0.09309571  1.6765873  1.8589620  2.0418018
    time_L1       -0.988409 0.02765751 -1.0428054 -0.9883557 -0.9343165
    trt_L1        -1.938388 0.12778199 -2.1892058 -1.9383272 -1.6879150
    time.X.trt_L1  1.001502 0.03665567  0.9297587  1.0014499  1.0735439

``` r
M_lc$summary.hyperpar[, 1:5]
```

                                                      mean         sd 0.025quant
    Precision for the lognormalsurv observations 0.9408026 0.04462779  0.8553777
    Precision for IDIntercept_L1                 4.1806718 0.75755043  2.9097039
                                                  0.5quant 0.975quant
    Precision for the lognormalsurv observations 0.9399609   1.031047
    Precision for IDIntercept_L1                 4.1063784   5.882486

The fixed effects are close to their true values and the residual
precision, 0.94, to 1, although a tenth of the measurements are known
only to be below the limit. A model that took the limit as the value of
those measurements would flatten the decline and shrink the effect of
treatment, and the residual variance:

``` r
M_naive <- joint_fit(formLong = y_cens ~ time * trt + (1 | id), family = "lognormal",
                     dataLong = markers, id = "id", timeVar = "time")
```

    Prepare model...

    ...done!

    Fit model...

    ...done!

``` r
data.frame(censored = c(M_lc$summary.fixed$mean, M_lc$summary.hyperpar$mean[1]),
           naive = c(M_naive$summary.fixed$mean, M_naive$summary.hyperpar$mean[1]),
           row.names = c(rownames(M_lc$summary.fixed), "residual precision"))
```

                         censored      naive
    Intercept_L1        1.8590224  1.7114611
    time_L1            -0.9884090 -0.8573998
    trt_L1             -1.9383878 -1.7861002
    time.X.trt_L1       1.0015022  0.8730677
    residual precision  0.9408026  1.0686349

## An ordinal marker

An ordinal marker takes ordered categories $1, \dots, K$, such as the
grades of a symptom. The **proportional odds model** (McCullagh 1980)
gives the probability of category $k$ or below through cut-points
$\alpha_1 < \dots < \alpha_{K-1}$ and the linear predictor,

$$P(Y_i(t) \le k) = \frac{e^{\alpha_k - \eta_i(t)}}{1 + e^{\alpha_k - \eta_i(t)}},$$

so that a larger $\eta_i(t)$ makes the higher categories more likely
(Rustand, van Niekerk, et al. 2026, sec. 3.8). The linear predictor has
no intercept, which the cut-points replace:

``` r
table(markers$y_ord)
```


      1   2   3   4   5 
    487 118 127 102 366 

``` r
M_pom <- joint_fit(formLong = y_ord ~ -1 + time * trt + (1 | id), family = "pom",
                   dataLong = markers, id = "id", timeVar = "time")
```

    Prepare model...

    ...done!

    Fit model...

    ...done!

``` r
M_pom$summary.fixed[, 1:5]
```

                         mean         sd  0.025quant    0.5quant 0.975quant
    time_L1       0.108412498 0.04615290  0.01790023 0.108334094  0.1993447
    trt_L1        0.675677013 0.22646581  0.23139177 0.675204614  1.1227980
    time.X.trt_L1 0.007807439 0.06308723 -0.11603264 0.007840535  0.1314721

``` r
M_pom$summary.hyperpar[, 1:5]
```

                                       mean         sd 0.025quant   0.5quant
    theta1 for POM                0.1314471 0.16417279 -0.1912272  0.1312648
    theta2 for POM               -0.7153500 0.08820607 -0.8897802 -0.7150821
    theta3 for POM               -0.6408657 0.08492986 -0.8084456 -0.6407349
    theta4 for POM               -0.7856205 0.09481714 -0.9739873 -0.7850393
    Precision for IDIntercept_L1  1.2881753 0.27306807  0.8418440  1.2576004
                                 0.975quant
    theta1 for POM                0.4551806
    theta2 for POM               -0.5424813
    theta3 for POM               -0.4740459
    theta4 for POM               -0.6006602
    Precision for IDIntercept_L1  1.9120245

R-INLA parameterises the cut-points by the first, $\theta_1 = \alpha_1$,
and the logarithms of the gaps between the next, $\theta_k =
\log(\alpha_k - \alpha_{k-1})$. Draws of the hyperparameters give the
cut-points’ posteriors:

``` r
set.seed(1)
theta <- inla.hyperpar.sample(10000, M_pom, intern = TRUE)[, 1:4]
alpha <- t(apply(theta, 1, function(th) cumsum(c(th[1], exp(th[-1])))))
data.frame(true = c(0.25, 0.75, 1.25, 1.75), mean = colMeans(alpha), sd = apply(alpha, 2, sd),
           row.names = paste0("alpha", 1:4))
```

           true      mean        sd
    alpha1 0.25 0.1331898 0.1623378
    alpha2 0.75 0.6230851 0.1631711
    alpha3 1.25 1.1515864 0.1660649
    alpha4 1.75 1.6092851 0.1690973

The cut-points are a little below their true values, and the effect of
treatment, 0.68, below its true value, 1, within their uncertainty; the
effect of time, 0.11, is close to its true 0.1. The treated subjects’
odds of being in a higher category are $e^{0.68} \approx 2.0$ times the
untreated’s. The random intercepts’ precision, 1.29, is a standard
deviation of about 0.88, close to the simulated 1.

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
official_fits <- list(multi = M_multi, zip = M_zip, two_part = M_tpm, censored = M_lc, naive = M_naive, pom = M_pom)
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
forked <- with_rinla_fork(function(markers) {
    suppressPackageStartupMessages(library(INLAjoint))
    model <- function(formLong, family, ...) {
        M <- joint(formLong = formLong, family = family, dataLong = markers, id = "id", timeVar = "time", run = FALSE,
                   ...)
        M$.args$control.compute$internal.opt <- FALSE
        M
    }
    fit <- function(formLong, family, ...) joint.run(model(formLong, family, ...))
    M_lc0 <- model(y_cens ~ time * trt + (1 | id), "lognormal")
    M_lc0$.args$family <- "lognormalsurv"
    M_lc0$.args$data$Yjoint <- inla.surv(markers$y_cens, ifelse(markers$censored == 1, 2, 1))
    fits <- list(
        multi = fit(list(y_gauss ~ time * trt + (1 | id), y_count ~ time * trt + (1 | id),
                         y_binary ~ time * trt + (1 | id)), c("gaussian", "poisson", "binomial"), corLong = TRUE),
        zip = fit(y_zip ~ time * trt + (1 | id), "zeroinflatedpoisson0"),
        two_part = fit(list(positive ~ time * trt + (1 | id), level ~ time * trt + (1 | id)),
                       c("binomial", "lognormal"), corLong = TRUE),
        censored = joint.run(M_lc0),
        naive = fit(y_cens ~ time * trt + (1 | id), "lognormal"),
        pom = fit(y_ord ~ -1 + time * trt + (1 | id), "pom"))
    list(fits = fits, build = rinla_build())
}, markers = markers)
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
deviations of the fixed effects and hyperparameters, in units of the
forked build’s posterior standard deviations:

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

|                         |   multi |     zip | two_part | censored |    naive |      pom |
|:------------------------|--------:|--------:|---------:|---------:|---------:|---------:|
| log marginal likelihood | 5.5e-07 | 9.4e-08 | -5.5e-07 | -1.5e+00 | -6.7e-08 | -2.0e-06 |
| fixed effects (sd)      | 4.7e-06 | 2.7e-06 |  1.1e-05 |  1.8e-02 |  2.8e-09 |  1.4e-06 |
| hyperparameters (sd)    | 2.7e-05 | 2.4e-05 |  4.1e-05 |  1.1e-01 |  1.1e-07 |  5.3e-06 |

The models differ little, and three fixes account for the differences,
as refits with the official program plus one fix, or with the forked
program without one, show:

- The censored marker’s model differs by up to 0.11 posterior standard
  deviations, and its log marginal likelihood is 1.5 lower: the official
  build’s `lognormalsurv` takes the probability of a censored
  measurement from an approximation of the normal distribution function
  whose tails are wrong ([R-INLA bug
  127](https://github.com/ecorecipes/r-inla/tree/fix/127-lognormalsurv-approximate-normal-cdf)).
  The forked program without that fix gives the official build’s fit.
- The other models’ hyperparameters and log marginal likelihoods differ
  in the last digits, through the skewness correction of the
  hyperparameters’ standard deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
  and their fixed effects through the units of the variational Bayes
  correction of the means (van Niekerk and Rue 2024) ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)).

## Summary

In this vignette we:

1.  Simulated seven longitudinal markers of 200 subjects, as in chapter
    3 of Rustand, van Niekerk, et al. (2026).
2.  Fitted Gaussian, Poisson and binary markers together, with
    correlated random intercepts, and drew the intercepts’ standard
    deviations and correlations.
3.  Fitted a zero-inflated count with a hurdle Poisson model.
4.  Fitted a semicontinuous marker with a two-part model, whose binary
    and log-normal parts have correlated random effects.
5.  Kept the measurements below a limit of detection as left-censored,
    and saw that taking the limit as their value biases the fit.
6.  Fitted an ordinal marker with a proportional odds model, and drew
    its cut-points.
7.  Refitted the models with R-INLA’s forked build, and named the fixes
    behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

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

<div id="ref-laird1982random" class="csl-entry">

Laird, Nan M., and James H. Ware. 1982. “Random-Effects Models for
Longitudinal Data.” *Biometrics* 38 (4): 963–74.
<https://doi.org/10.2307/2529876>.

</div>

<div id="ref-lambert1992zero" class="csl-entry">

Lambert, Diane. 1992. “Zero-Inflated Poisson Regression, with an
Application to Defects in Manufacturing.” *Technometrics* 34 (1): 1–14.
<https://doi.org/10.2307/1269547>.

</div>

<div id="ref-mccullagh1980regression" class="csl-entry">

McCullagh, Peter. 1980. “Regression Models for Ordinal Data.” *Journal
of the Royal Statistical Society Series B: Statistical Methodology* 42
(2): 109–27. <https://doi.org/10.1111/j.2517-6161.1980.tb01109.x>.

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

<div id="ref-olsen2001two" class="csl-entry">

Olsen, Maren K, and Joseph L Schafer. 2001. “A Two-Part Random-Effects
Model for Semicontinuous Longitudinal Data.” *Journal of the American
Statistical Association* 96 (454): 730–45.
<https://doi.org/10.1198/016214501753168389>.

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

<div id="ref-rustand2024joint" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Teixeira Krainski, and Håvard
Rue. 2024. *Joint Modeling of Multivariate Longitudinal and Survival
Outcomes with the R Package INLAjoint*. arXiv preprint arXiv:2402.08335.
<https://doi.org/10.48550/arXiv.2402.08335>.

</div>

<div id="ref-rustand2024fast" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Teixeira Krainski, Håvard Rue,
and Cécile Proust-Lima. 2024. “Fast and Flexible Inference for Joint
Models of Multivariate Longitudinal and Survival Data Using Integrated
Nested Laplace Approximations.” *Biostatistics* 25 (2): 429–48.
<https://doi.org/10.1093/biostatistics/kxad019>.

</div>

<div id="ref-rustand2026bayesian" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Krainski, and Håvard Rue. 2026.
*Bayesian Survival, Longitudinal, and Joint Models with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781003646822>.

</div>

<div id="ref-rustand2026inlajoint" class="csl-entry">

Rustand, Denis, Elias Teixeira Krainski, Håvard Rue, and Janet van
Niekerk. 2026. *INLAjoint: Multivariate Joint Modeling for Longitudinal
and Time-to-Event Outcomes with INLA*.
<https://CRAN.R-project.org/package=INLAjoint>.

</div>

<div id="ref-tobin1958estimation" class="csl-entry">

Tobin, James. 1958. “Estimation of Relationships for Limited Dependent
Variables.” *Econometrica* 26 (1): 24–36.
<https://doi.org/10.2307/1907382>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
