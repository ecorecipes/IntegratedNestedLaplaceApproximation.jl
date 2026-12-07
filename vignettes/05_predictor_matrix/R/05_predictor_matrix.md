# The predictor matrix, linear combinations, constraints and stacks in R-INLA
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
- [The predictor matrix](#the-predictor-matrix)
- [A term’s own matrix](#a-terms-own-matrix)
- [The values of a term](#the-values-of-a-term)
- [Linear combinations](#linear-combinations)
- [Constraints](#constraints)
- [Data stacks](#data-stacks)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

In a latent Gaussian model each observation depends on the latent field
through its linear predictor. By default the formula builds it: each
observation gets the intercept, its covariates times their coefficients,
and one node of each random effect. INLA can also combine the latent
field more freely, and compute the posteriors of combinations of it
(Gómez-Rubio 2020, ch. 6):

| Feature | R-INLA | Use |
|:---|:---|:---|
| predictor matrix | `control.predictor = list(A = A)` | observations that are linear combinations of the predictor |
| a term’s matrix | `f(..., A.local = A)` | a term that enters an observation through several of its nodes |
| values | `f(..., values = v)` | the values at which a term is defined |
| linear combinations | `lincomb = inla.make.lincombs(...)` | the posteriors of linear combinations of the latent field |
| constraints | `f(..., constr, extraconstr)` | linear constraints, which make terms identifiable |
| data stacks | `inla.stack()` | blocks of data, each with its own predictor matrix |

The main example is a classic of smoothing binary time series: the
rainfall in Tokyo on each day of the year (Kitagawa 1987; Rue and Held
2005). Small simulated data sets, after R-INLA’s vignettes on the
A-local feature (Rue 2025), on `values` (Rue and Sørbye 2025) and on
factors in stacks (Krainski 2023), show the other features. The vignette
follows Gómez-Rubio (2020, sec. 6.2, §6.3 and §6.6) and Krainski et al.
(2019, sec. 1.6.4). It fits the models with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2026), an R
(R Core Team 2026) package, and draws the figures with ggplot2 (Wickham
2016). The [Julia vignette](../05_predictor_matrix.qmd) fits the same
models with IntegratedNestedLaplaceApproximation.jl (Frost 2026) in
Julia (Bezanson et al. 2017).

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
them, so the last digits of its results vary from run to run. TAUCS also
avoids the expired evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

For each day of the year, `time`, the Tokyo data give the number of the
years 1983 and 1984 in which more than 1 mm of rain fell in Tokyo on
that day, `y`, out of `n`: 2, or 1 for 29 February (Kitagawa 1987):

``` r
tokyo <- read.csv("../tokyo.csv")
head(tokyo, 5)
```

      y n time
    1 0 2    1
    2 0 2    2
    3 1 2    3
    4 1 2    4
    5 0 2    5

The simulated data sets are described where they are used.

## The model

The number of rainy years on day $t$ is binomial, with a probability of
rain $p_t$ that varies smoothly over the year:

$$y_t \sim \text{Binomial}(n_t, p_t), \qquad
\operatorname{logit}(p_t) = \beta_0 + f_t, \qquad t = 1, \dots, 366 .$$

The smooth effect $f$ is a cyclic second-order random walk: its second
differences $f_{t+1} - 2 f_t + f_{t-1}$ are independent
$N(0, \tau^{-1})$, and day 366 is followed by day 1 (Rue and Held 2005).
A random walk sets the differences between its values but not their
level, so by default `rw2` is constrained to sum to zero, which leaves
the level to the intercept. The precision $\tau$ has R-INLA’s default
log-gamma prior:

``` r
formula <- y ~ 1 + f(time, model = "rw2", cyclic = TRUE)
```

## Fitting the model

``` r
fit <- inla(formula, family = "binomial", Ntrials = n, data = tokyo,
            control.predictor = list(compute = TRUE))
summary(fit)
```

    Time used:
        Pre = 0.786, Running = 0.684, Post = 0.0338, Total = 1.5 
    Fixed effects:
                  mean   sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -1.116 0.09     -1.293   -1.116      -0.94 -1.116   0

    Random effects:
      Name    Model
        time RW2 model

    Model hyperparameters:
                           mean       sd 0.025quant 0.5quant 0.975quant    mode
    Precision for time 19737.28 15317.68    3828.91 15384.66   61425.01 9200.18

    Marginal log-Likelihood:  -334.13 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects

The intercept is the log-odds of rain averaged over the days of the
year:

``` r
fit$summary.fixed
```

                     mean         sd 0.025quant  0.5quant 0.975quant      mode
    (Intercept) -1.116135 0.08982801  -1.292532 -1.116048 -0.9402346 -1.116048
                         kld
    (Intercept) 2.796622e-10

### Hyperparameters

``` r
fit$summary.hyperpar
```

                           mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for time 19737.28 15317.68   3828.906 15384.66   61425.01 9200.185

### Random effects

The smooth effect of the first days of the year:

``` r
head(fit$summary.random$time, 5)
```

      ID       mean        sd 0.025quant   0.5quant 0.975quant       mode
    1  1 -0.7355376 0.2882075  -1.286641 -0.7413906 -0.1507685 -0.7412244
    2  2 -0.7281994 0.2882155  -1.278824 -0.7342274 -0.1429523 -0.7340695
    3  3 -0.7215478 0.2881259  -1.271663 -0.7276928 -0.1361761 -0.7275421
    4  4 -0.7156554 0.2879210  -1.265211 -0.7218545 -0.1305606 -0.7217099
    5  5 -0.7105352 0.2875964  -1.259471 -0.7167253 -0.1261275 -0.7165853
               kld
    1 1.028938e-07
    2 1.070652e-07
    3 1.099631e-07
    4 1.113789e-07
    5 1.112541e-07

### Fitted values

The fitted values are the daily probabilities of rain:

``` r
p <- fit$summary.fitted.values
ggplot(cbind(tokyo, p), aes(time)) +
    geom_ribbon(aes(ymin = `0.025quant`, ymax = `0.975quant`), alpha = 0.3) +
    geom_line(aes(y = mean)) +
    geom_point(aes(y = y / n), size = 0.8, alpha = 0.5) +
    labs(x = "day of the year", y = "probability of rain") +
    theme_minimal()
```

<div id="fig-tokyo">

![](05_predictor_matrix_files/figure-commonmark/fig-tokyo-1.svg)

Figure 1: Posterior mean and 95% credible interval of the probability of
rain on each day of the year in Tokyo, with the observed proportions of
rainy years.

</div>

The probability of rain peaks three times, in early April, in late June,
the rainy season, and in late September, and is lowest in December and
January.

## The predictor matrix

A predictor matrix $A$ makes the predictor of each observation a linear
combination of the predictors that the formula defines, $\eta^* = A
\eta$ (Gómez-Rubio 2020, sec. 6.2). In `lagged.csv`, simulated after Rue
(2025), each response depends on two nodes of an iid effect,

$$y_i = 1 + x_i + x_{i-1} + \epsilon_i, \qquad i = 1, \dots, 100,$$

with $x_0 = 0$ and standard normal $x_i$ and $\epsilon_i$. With
$A = I + L$, where $L$ shifts the predictor down by one row,
$\eta^*_i = \eta_i + \eta_{i-1}$:

``` r
lagged <- read.csv("../lagged.csv")
n <- nrow(lagged)
shift <- sparseMatrix(i = 2:n, j = 1:(n - 1), x = 1, dims = c(n, n))
fit_A <- inla(y ~ 1 + f(i, model = "iid"), data = lagged,
              control.predictor = list(A = Diagonal(n) + shift, compute = TRUE))
fit_A$summary.fixed
```

                    mean         sd 0.025quant  0.5quant 0.975quant      mode
    (Intercept) 0.404846 0.08290189  0.2412519 0.4049141  0.5680375 0.4049092
                         kld
    (Intercept) 3.661388e-08

The matrix multiplies the whole predictor, the intercept included, which
enters each observation twice: its estimate is about half that of the
fits below. R-INLA warns about this whenever a predictor matrix is given
with an intercept in the formula (the warning is not shown here).

## A term’s own matrix

To let only the iid effect enter through two nodes, give the term a
matrix of its own: `A.local` adds $\sum_j A_{ij} x_j$ to the predictor
of observation $i$, besides the node that the term’s index gives it.
Here `A.local = shift` adds $x_{i-1}$. The same model can be written
with a copy of the effect at the previous index, `im` (Gómez-Rubio 2020,
sec. 6.5):

``` r
fit_local <- inla(y ~ 1 + f(i, model = "iid", A.local = shift), data = c(as.list(lagged), list(shift = shift)))
lagged$im <- c(NA, 1:(n - 1))
fit_copy <- inla(y ~ 1 + f(i, model = "iid") + f(im, copy = "i"), data = lagged)
fits <- list(fit_A, fit_local, fit_copy)
data.frame(model = c("predictor matrix", "term's matrix", "copy"),
           intercept = sapply(fits, function(f) f$summary.fixed[1, "mean"]),
           sd = sapply(fits, function(f) f$summary.fixed[1, "sd"]),
           mlik = sapply(fits, function(f) f$mlik[1, 1]))
```

                 model intercept         sd      mlik
    1 predictor matrix 0.4048460 0.08290189 -200.9349
    2    term's matrix 0.7989597 0.16503578 -200.4932
    3             copy 0.7989621 0.16502631 -200.4939

The term’s own matrix and the copy fit the same model: their intercepts
agree to five digits, consistent with the simulation’s 1, and their log
marginal likelihoods differ by 0.0007. A copy is only nearly exact:
R-INLA ties it to the original by a large fixed precision rather than
equating them (Rue 2025).

## The values of a term

A term is defined at the sorted distinct values of its index, unless
`values` gives them (Rue and Sørbye 2025). `years.csv` is simulated
after Rue and Sørbye (2025): around a level of 10, an AR(1) process over
the years 2000–2025, with lag-one correlation 0.8, plus noise, without
the years 2021 and 2022:

``` r
years <- read.csv("../years.csv")
years$year[20:24]
```

    [1] 2019 2020 2023 2024 2025

Without `values`, an AR(1) term has a node for each year in the data,
and treats the years on either side of the gap, 2020 and 2023, as
neighbours. With `values = 2000:2025` it has a node for each year:

``` r
fit_years <- inla(y ~ 1 + f(year, model = "ar1"), data = years)
fit_values <- inla(y ~ 1 + f(year, model = "ar1", values = 2000:2025), data = years)
fits <- list(fit_years, fit_values)
data.frame(values = c("from the data", "2000:2025"),
           nodes = sapply(fits, function(f) nrow(f$summary.random$year)),
           rho = sapply(fits, function(f) f$summary.hyperpar["Rho for year", "mean"]),
           sd = sapply(fits, function(f) f$summary.hyperpar["Rho for year", "sd"]))
```

             values nodes       rho        sd
    1 from the data    24 0.7640512 0.1137497
    2     2000:2025    26 0.7672822 0.1110464

``` r
ar <- fit_values$summary.random$year
ggplot(ar, aes(ID, fit_values$summary.fixed[1, "mean"] + mean)) +
    geom_line() +
    geom_point(aes(year, y), data = years) +
    labs(x = "year", y = "y") +
    theme_minimal()
```

<div id="fig-years">

![](05_predictor_matrix_files/figure-commonmark/fig-years-1.svg)

Figure 2: Posterior means of the intercept plus the AR(1) term with a
node for each year, with the data.

</div>

R-INLA warns when an AR(1) term has irregular locations and no `values`
(the warning is not shown here). The two estimates of $\rho$ hardly
differ here, but the models do: without `values` the term has no nodes
for 2021 and 2022, and puts 2020 and 2023 one step apart, where the
simulation put them three. With `values`, the term’s posterior means at
2021 and 2022 interpolate between those of 2020 and 2023
(<a href="#fig-years" class="quarto-xref">Figure 2</a>).

## Linear combinations

Linear combinations of the latent field have posterior marginals of
their own, computed with the fit but without changing it (Gómez-Rubio
2020, sec. 6.3; Krainski et al. 2019, sec. 1.6.4). In 1984, a leap year,
day $t$ fell in the month given by:

``` r
month <- as.integer(format(as.Date("1984-01-01") + tokyo$time - 1, "%m"))
```

The log-odds of rain averaged over the days of each month is the
intercept plus the average of $f$ over the month’s days: a combination
with weight 1 on the intercept and a row of weights on the nodes of $f$,
one row for each month:

``` r
W <- t(sapply(1:12, function(m) (month == m) / sum(month == m)))
lincombs <- inla.make.lincombs("(Intercept)" = rep(1, 12), time = W)
fit_lc <- inla(formula, family = "binomial", Ntrials = n, data = tokyo, lincomb = lincombs)
monthly <- fit_lc$summary.lincomb.derived
data.frame(month = month.abb, mean = monthly$mean, sd = monthly$sd, lower = monthly$`0.025quant`,
           upper = monthly$`0.975quant`)
```

       month       mean        sd      lower       upper
    1    Jan -1.8083475 0.2721238 -2.3408204 -1.27208172
    2    Feb -1.5535290 0.2632458 -2.0822479 -1.04787800
    3    Mar -0.8375669 0.2241791 -1.2729429 -0.39342872
    4    Apr -0.7622315 0.2180694 -1.1877160 -0.33151900
    5    May -1.0179759 0.2447000 -1.5138734 -0.55495259
    6    Jun -0.3592421 0.2189621 -0.7807881  0.07792191
    7    Jul -0.5895420 0.2127612 -1.0058210 -0.17039617
    8    Aug -1.1258463 0.2511761 -1.6355058 -0.65140576
    9    Sep -0.6727124 0.2218441 -1.1014116 -0.23106617
    10   Oct -0.9394460 0.2256033 -1.3790409 -0.49377521
    11   Nov -1.7372681 0.2744479 -2.2887786 -1.21079594
    12   Dec -1.9865709 0.2851350 -2.5517519 -1.43161168

The log-odds of rain is highest in June, the rainy season, at $-0.36$,
and lowest in December and January, at $-1.99$ and $-1.81$.

## Constraints

The sum-to-zero constraint of the random walk makes the intercept the
log-odds averaged over the year. Other constraints identify the random
walk in other ways (Gómez-Rubio 2020, sec. 6.6): here `constr = FALSE`
drops the default constraint, and `extraconstr`, a matrix $A$ and a
vector $e$ for the constraints $A f = e$, makes $f$ average zero over
January instead. The intercept is then January’s log-odds:

``` r
january <- matrix((month == 1) / 31, nrow = 1)
formula_jan <- y ~ 1 + f(time, model = "rw2", cyclic = TRUE, constr = FALSE,
                         extraconstr = list(A = january, e = 0))
fit_jan <- inla(formula_jan, family = "binomial", Ntrials = n, data = tokyo,
                control.predictor = list(compute = TRUE))
fit_jan$summary.fixed
```

                     mean        sd 0.025quant  0.5quant 0.975quant      mode
    (Intercept) -1.800437 0.2772938  -2.342355 -1.801319  -1.253431 -1.801305
                         kld
    (Intercept) 4.954063e-09

The constraint changes how the predictor is split between the intercept
and the random walk. It also changes the fit a little, as Gómez-Rubio
(2020, sec. 6.6) warns after Goicoa et al. (2018): the posterior medians
of the random walk’s precision under the two constraints, and the
largest change in the posterior means of the daily probabilities of
rain, also in units of their posterior standard deviations:

``` r
d <- fit_jan$summary.fitted.values$mean - fit$summary.fitted.values$mean
list(precision = c(fit$summary.hyperpar[1, "0.5quant"], fit_jan$summary.hyperpar[1, "0.5quant"]),
     largest_change = max(abs(d)), in_sd = max(abs(d) / fit$summary.fitted.values$sd))
```

    $precision
    [1] 15384.66 11917.81

    $largest_change
    [1] 0.01226413

    $in_sd
    [1] 0.1845918

The posterior median of the precision falls from about 15,400 to about
11,900, and the probabilities of rain move by up to 0.012, about a fifth
of their posterior standard deviation. The new intercept, January’s
log-odds, is $-1.80$, close to the January combination above.

## Data stacks

A data stack holds blocks of data, each with its own predictor matrix
and effects, and tags their rows, so that the results of each block can
be found after the fit (Krainski et al. 2019). A common use is
prediction: a block with the data and a block of new cases with missing
responses. `factors.csv`, simulated after Krainski (2023), has 12
observations of

$$y = 3a - b + 2(d - 1) + x + \epsilon$$

for two binary covariates $a$ and $b$, a factor $d$ with levels 0, 1 and
2, a uniform covariate $x$ and errors $\epsilon$ of standard deviation
0.1:

``` r
factors <- read.csv("../factors.csv")
factors$d <- factor(factors$d)
head(factors, 5)
```

      a b d      x       y
    1 0 0 0 0.8024 -1.1212
    2 1 0 0 0.4704  1.5362
    3 0 1 0 0.6216 -2.4854
    4 1 1 0 0.7892  0.7368
    5 0 0 1 0.9445  1.1098

In a stack, a factor is safest as the columns of its design matrix
(Krainski 2023): here the indicators of levels 1 and 2 of $d$, level 0
being the reference, and a column of ones for the intercept, `b0`. The
prediction block holds two new cases:

``` r
design <- function(df) data.frame(b0 = 1, model.matrix(~ a + b + d + x, df)[, -1])
new_cases <- data.frame(a = c(0, 1), b = c(1, 0), d = factor(c(0, 2), levels = levels(factors$d)), x = 0.5)
estimation <- inla.stack(data = list(y = factors$y), A = list(1), effects = list(design(factors)), tag = "est")
prediction <- inla.stack(data = list(y = NA), A = list(1), effects = list(design(new_cases)), tag = "pred")
stack <- inla.stack(estimation, prediction)
fit_stack <- inla(y ~ 0 + b0 + a + b + d1 + d2 + x, data = inla.stack.data(stack),
                  control.predictor = list(A = inla.stack.A(stack), compute = TRUE))
fit_stack$summary.fixed
```

            mean         sd 0.025quant  0.5quant 0.975quant      mode          kld
    b0 -1.981082 0.15618322 -2.2944862 -1.981101 -1.6675582 -1.981096 2.786093e-05
    a   2.958994 0.08032002  2.7977715  2.959000  3.1201808  2.958999 2.788621e-05
    b  -1.029734 0.07731251 -1.1849083 -1.029732 -0.8745713 -1.029733 2.788932e-05
    d1  2.041306 0.09541719  1.8497751  2.041315  2.2327853  2.041313 2.788359e-05
    d2  4.074890 0.10082263  3.8725011  4.074901  4.2772089  4.074898 2.787921e-05
    x   1.018163 0.16074936  0.6954858  1.018179  1.3407427  1.018175 2.786454e-05

`inla.stack.index()` gives the rows of each tag, here those of the
predictions:

``` r
fit_stack$summary.fitted.values[inla.stack.index(stack, "pred")$data, ]
```

                              mean         sd 0.025quant  0.5quant 0.975quant
    fitted.APredictor.13 -2.501738 0.08745613  -2.677105 -2.501745  -2.326326
    fitted.APredictor.14  5.561886 0.08368085   5.394054  5.561891   5.729691
                              mode
    fitted.APredictor.13 -2.501756
    fitted.APredictor.14  5.561898

The coefficients are close to those of the simulation: $-2$ for the
intercept, 3 for $a$, $-1$ for $b$, 2 and 4 for levels 1 and 2 of $d$,
and 1 for $x$. The two predictions, $-2.50$ and $5.56$, are close to the
means of the new cases, $-2.5$ and $5.5$.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the models with the forked
build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variables `INLA_FORK_LIB` and `INLA_FORK_CALL` (see the
vignettes’ README), and writes the summaries of both builds’ fits for
the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(tokyo = fit, lincombs = fit_lc, january = fit_jan, predictor_matrix = fit_A,
                      term_matrix = fit_local, copy = fit_copy, years = fit_years, values = fit_values,
                      stack = fit_stack)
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
forked <- with_rinla_fork(function(tokyo, lagged, years, stack_data, stack_A, lincombs, january) {
    library(Matrix)
    n <- nrow(lagged)
    shift <- sparseMatrix(i = 2:n, j = 1:(n - 1), x = 1, dims = c(n, n))
    formula <- y ~ 1 + f(time, model = "rw2", cyclic = TRUE)
    fit_tokyo <- function(formula, ...) inla(formula, family = "binomial", Ntrials = n, data = tokyo, ...)
    fits <- list(
        tokyo = fit_tokyo(formula, control.predictor = list(compute = TRUE)),
        lincombs = fit_tokyo(formula, lincomb = lincombs),
        january = fit_tokyo(y ~ 1 + f(time, model = "rw2", cyclic = TRUE, constr = FALSE,
                                      extraconstr = list(A = january, e = 0)),
                            control.predictor = list(compute = TRUE)),
        predictor_matrix = inla(y ~ 1 + f(i, model = "iid"), data = lagged,
                                control.predictor = list(A = Diagonal(n) + shift, compute = TRUE)),
        term_matrix = inla(y ~ 1 + f(i, model = "iid", A.local = shift),
                           data = c(as.list(lagged), list(shift = shift))),
        copy = inla(y ~ 1 + f(i, model = "iid") + f(im, copy = "i"), data = lagged),
        years = inla(y ~ 1 + f(year, model = "ar1"), data = years),
        values = inla(y ~ 1 + f(year, model = "ar1", values = 2000:2025), data = years),
        stack = inla(y ~ 0 + b0 + a + b + d1 + d2 + x, data = stack_data,
                     control.predictor = list(A = stack_A, compute = TRUE)))
    list(fits = fits, build = rinla_build())
}, tokyo = tokyo, lagged = lagged, years = years, stack_data = inla.stack.data(stack),
   stack_A = inla.stack.A(stack), lincombs = lincombs, january = january)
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
deviations of the fixed effects, the hyperparameters and the linear
combinations, in units of the forked build’s posterior standard
deviations:

``` r
largest <- function(a, b) {
    if (NROW(b) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar),
      "linear combinations (sd)" = largest(a$summary.lincomb.derived, b$summary.lincomb.derived))
})
knitr::kable(ifelse(is.na(differences), "", ifelse(abs(differences) >= 1, sprintf("%.0f", differences),
                                                     sprintf("%.1e", differences))), align = "r")
```

|  | tokyo | lincombs | january | predictor_matrix | term_matrix | copy | years | values | stack |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| log marginal likelihood | 4.4e-07 | 4.4e-07 | 3.8e-07 | -8.6e-04 | 2.5e-03 | 1.8e-03 | 2.2e-04 | 1.3e-03 | 4.2e-05 |
| fixed effects (sd) | 1.9e-07 | 1.9e-07 | 5.7e-08 | 2.0e-05 | 1.6e-04 | 1.1e-04 | 1.9e-04 | 5.9e-04 | 3.5e-05 |
| hyperparameters (sd) | 5.0e-08 | 5.0e-08 | 1.1e-08 | 2.8e-04 | 3.3e-03 | 2.3e-03 | 4.4e-03 | 1.2e-02 | 8.5e-07 |
| linear combinations (sd) |  | 3.8e-07 |  |  |  |  |  |  |  |

The two builds agree to within 0.012 posterior standard deviations. Fits
with the official program plus a single fix show which fixes explain the
differences:

- the fix of the log posterior of the hyperparameters for all-Gaussian
  data, which R-INLA took from an expansion of the likelihood whose
  terms cancel ([R-INLA bug
  131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
  explains nearly all those of the six models with Gaussian data: up to
  0.012 posterior standard deviations, in the precision of the
  observations of the model with `values`, and up to
  $2.5 \times 10^{-3}$ in the log marginal likelihoods;
- the fix of the skewness correction of the hyperparameters’ standard
  deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
  explains all but about $5 \times 10^{-8}$ of those of the binomial
  models of the rainfall: it moves the summaries of the hyperparameters
  and the log marginal likelihoods, and through them the rest. It moves
  the log marginal likelihoods of the Gaussian models by up to
  $2 \times 10^{-5}$;
- the fix of the units of the variational Bayes correction of the means
  (van Niekerk and Rue 2024) ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
  explains the remainder, in the intercept of the binomial models.

## Summary

In this vignette we:

1.  Fitted a binomial model with a cyclic second-order random walk to
    the daily rainfall in Tokyo.
2.  Made each predictor the sum of two with a predictor matrix, and saw
    that it multiplies every term, the intercept included.
3.  Let only one term enter through two of its nodes, with `A.local` and
    with a copy.
4.  Defined an AR(1) term at years without data with `values`.
5.  Computed the posteriors of the monthly log-odds of rain as linear
    combinations of the latent field.
6.  Replaced the default sum-to-zero constraint of a random walk by an
    extra constraint.
7.  Predicted new cases from a data stack, with a factor given by its
    design matrix.
8.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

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

<div id="ref-goicoa2018spatio" class="csl-entry">

Goicoa, T., A. Adin, M. D. Ugarte, and J. S. Hodges. 2018. “In
Spatio-Temporal Disease Mapping Models, Identifiability Constraints
Affect PQL and INLA Results.” *Stochastic Environmental Research and
Risk Assessment* 32 (3): 749–70.
<https://doi.org/10.1007/s00477-017-1405-0>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-kitagawa1987non" class="csl-entry">

Kitagawa, Genshiro. 1987. “Non-Gaussian State—Space Modeling of
Nonstationary Time Series.” *Journal of the American Statistical
Association* 82 (400): 1032–41.
<https://doi.org/10.1080/01621459.1987.10478534>.

</div>

<div id="ref-krainski2023avoiding" class="csl-entry">

Krainski, Elias T. 2023. *Avoiding Trouble with Factors in Inla.stack*.
R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/stack-with-factors.Rmd>.

</div>

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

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

<div id="ref-rue2025local" class="csl-entry">

Rue, Håvard. 2025. *The <span class="nocase">A-local</span> Feature*.
R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/A-local.Rmd>.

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

<div id="ref-rue2025note" class="csl-entry">

Rue, Håvard, and Sigrunn Holbek Sørbye. 2025. *A Note about Values*.
R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/a-note-about-values.Rmd>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
