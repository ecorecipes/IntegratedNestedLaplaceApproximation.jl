# Group-wise model criticism and conflict diagnostics, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
- [Checking single observations](#checking-single-observations)
- [Checking groups: node-splitting](#checking-groups-node-splitting)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Checks of a model by its observations, such as conditional predictive
ordinates, ask whether each observation fits the others. A group of
observations, such as the measurements of one subject, can be in
conflict with the rest without any single observation looking odd.
**Node-splitting** checks a group $j$ by comparing two estimates of its
linear predictors $\boldsymbol\eta_j$: one from the other groups’ data,
$\pi(\boldsymbol\eta_j \mid \mathbf{y}_{-j})$, and one from the group’s
own data, $\pi(\boldsymbol\eta_j \mid \mathbf{y}_j)$ (Marshall and
Spiegelhalter 2007; Presanis et al. 2013). With $\boldsymbol\mu_j$ and
$\boldsymbol\Sigma_j$ the mean and covariance of their difference,

$$\Delta_j = \boldsymbol\mu_j^\top \boldsymbol\Sigma_j^{-} \boldsymbol\mu_j$$

has approximately a $\chi^2$ distribution, with the rank of
$\boldsymbol\Sigma_j$ as its degrees of freedom, if the group agrees
with the others, and a small upper-tail probability flags a conflict
(Ferkingstad et al. 2017). The hyperparameters are shared between the
groups: the second fit takes the first fit’s posterior of them as its
prior, so that the group’s own data do not inform them twice (a “cut”).

| Term | Meaning |
|:---|:---|
| $y_{ij}$ | the weight of rat $i$ at age $t_j$ |
| $\beta_0$, $\beta_1$ | the mean intercept and growth rate |
| $(\psi_{i0}, \psi_{i1})$ | rat $i$’s deviations from them, with precision matrix $\boldsymbol\Omega$ |
| $\boldsymbol\eta_j$ | the linear predictors of group $j$ |
| $\Delta_j$, $p_j$ | the discrepancy of group $j$, and its conflict p-value |

The vignette follows the growth curves of rats of Ferkingstad et al.
(2017, sec. 4.1), who check each rat for conflict with the others, after
Presanis et al. (2013); the data are the BUGS example “Rats” (Gelfand et
al. 1990; Lunn et al. 2000; Goudie et al. 2020). The models are fitted
with integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and R (R Core
Team 2026), with figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../11_model_criticism.qmd) fits the same models with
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
them, so the last digits of its results vary from run to run. A tuning
step at start-up is timed even so; rarely, it changes the last digits of
a fit with many likelihood terms. TAUCS also avoids R-INLA’s default
solver, sTiles, whose evaluation licence has expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

Thirty young rats were weighed at ages of 8, 15, 22, 29 and 36 days
(Gelfand et al. 1990). The weights are distributed with the BUGS
examples, whose MultiBUGS pages state no licence for them, so they are
not part of this repository: this vignette reads them from the MultiBUGS
example, checks them, and writes the CSV file that the Julia vignette
reads (render this vignette first).

``` r
page <- paste(readLines("https://www.multibugs.org/examples/latest/Ratsdata.html", warn = FALSE), collapse = " ")
text <- gsub("&nbsp;", " ", gsub("<[^>]+>", " ", page))
values <- function(name) {
    found <- regmatches(text, regexpr(paste0(name, "\\s*=\\s*c\\([^)]*\\)"), text))
    as.numeric(strsplit(sub("^[^(]*\\(", "", found), "[ ,)]+")[[1]])
}
ages <- values("x")
weights <- values(".Data")
stopifnot(length(ages) == 5, length(weights) == 150, sum(weights) == 36398)
rats <- data.frame(rat = rep(1:30, each = 5), day = rep(ages, 30), weight = weights)
write.csv(rats, "../rats.csv", row.names = FALSE)
head(rats)
```

      rat day weight
    1   1   8    151
    2   1  15    199
    3   1  22    246
    4   1  29    283
    5   1  36    320
    6   2   8    145

The BUGS data list the weights rat by rat, which fills the data frame in
that order.

``` r
ggplot(rats, aes(day, weight, group = rat)) +
    geom_line(colour = "grey70") +
    geom_line(data = rats[rats$rat == 9, ], linewidth = 1) +
    labs(x = "age (days)", y = "weight (g)") +
    theme_minimal()
```

<div id="fig-rats">

![](11_model_criticism_files/figure-commonmark/fig-rats-1.svg)

Figure 1: Weights of 30 rats at five ages; rat 9 in black.

</div>

## The model

Each rat grows along its own line, with an intercept and a slope that
deviate from the mean ones by a pair of correlated random effects:

$$y_{ij} \sim N(\mu_{ij}, \tau^{-1}), \qquad
\mu_{ij} = \beta_0 + \beta_1 t_j + \psi_{i0} + \psi_{i1} t_j, \qquad
(\psi_{i0}, \psi_{i1})^\top \sim N_2(\mathbf{0}, \boldsymbol\Omega^{-1}).$$

As Ferkingstad et al. (2017), the coefficients have normal priors of
precision $10^{-6}$, the precision $\tau$ of the measurements a gamma
prior of shape and rate 0.001, and $\boldsymbol\Omega$ a Wishart prior
$W_2(r, \mathbf{R}^{-1})$ with $\mathbf{R} = \text{diag}(200, 0.2)$,
under which $E(\boldsymbol\Omega) = r\mathbf{R}^{-1}$. They take
$r = 2$, as the BUGS example does; R-INLA’s Wishart prior needs
$r \geq 3$ for a $2 \times 2$ matrix, so $r = 3$ here, a slightly more
informative prior.

R-INLA’s `iid2d` model holds the 30 pairs of effects as one vector of
60, the intercepts first; the slopes enter the predictor through a copy
of the second half, weighted by the age (`f(slope, day, copy = "rat")`).
R-INLA’s `wishart2d` prior takes the parameters
$(r, R_{11}, R_{22}, R_{12})$:

``` r
rats$slope <- rats$rat + 30
wishart <- list(theta1 = list(prior = "wishart2d", param = c(3, 200, 0.2, 0)))
formula <- weight ~ day + f(rat, model = "iid2d", n = 60, hyper = wishart) + f(slope, day, copy = "rat")
noise <- list(hyper = list(prec = list(prior = "loggamma", param = c(0.001, 0.001))))
fixed <- list(prec.intercept = 1e-6, prec = 1e-6)
```

## Fitting the model

`cpo = TRUE` asks for the conditional predictive ordinates and the
probability integral transforms (PIT) of the weights (Held et al. 2010):

``` r
fit <- inla(formula, data = rats, control.family = noise, control.fixed = fixed,
            control.compute = list(cpo = TRUE))
```

## Results

### Fixed effects

``` r
fit$summary.fixed
```

                      mean        sd 0.025quant   0.5quant 0.975quant       mode
    (Intercept) 106.567082 2.2453507 102.149506 106.567091 110.984610 106.567090
    day           6.185722 0.1019982   5.984985   6.185722   6.386459   6.185722
                         kld
    (Intercept) 1.990893e-08
    day         2.287798e-08

The rats weigh about 107 g at birth, by extrapolation, and gain about
6.2 g a day.

### Hyperparameters

``` r
fit$summary.hyperpar
```

                                                    mean          sd   0.025quant
    Precision for the Gaussian observations  0.027294734 0.003835208  0.020474713
    Precision for rat (component 1)          0.009879823 0.002317520  0.005950895
    Precision for rat (component 2)          4.475548763 1.024088259  2.776688671
    Rho1:2 for rat                          -0.099146481 0.137393430 -0.364246918
                                                0.5quant 0.975quant         mode
    Precision for the Gaussian observations  0.027046377 0.03554312  0.026587209
    Precision for rat (component 1)          0.009667087 0.01501598  0.009314825
    Precision for rat (component 2)          4.369356048 6.78617165  4.172535740
    Rho1:2 for rat                          -0.100470836 0.17343299 -0.101901860

The standard deviations of the intercepts and of the slopes,
$1/\sqrt{\tau_\psi}$:

``` r
sapply(fit$marginals.hyperpar[2:3], function(m) inla.emarginal(function(t) 1 / sqrt(t), m))
```

    Precision for rat (component 1) Precision for rat (component 2) 
                         10.2694938                       0.4818756 

The rats’ intercepts vary with a standard deviation of about 10 g, and
their growth rates with one of about 0.5 g a day, almost independently
of each other.

## Checking single observations

The PIT of an observation is the probability, under the model fitted to
the other observations, of a value at most the observed one; values near
0 or 1 flag observations that the model predicts badly (Held et al.
2010):

``` r
rats$pit <- fit$cpo$pit
rats[rats$pit < 0.01 | rats$pit > 0.99, c("rat", "day", "weight", "pit")]
```

       rat day weight          pit
    11   3   8    147 7.129875e-04
    14   3  29    312 9.970967e-01
    15   3  36    328 5.945257e-05
    20   4  36    297 6.205151e-03
    44   9  29    350 9.992859e-01
    72  15  15    216 9.938710e-01

``` r
c(failures = sum(fit$cpo$failure > 0), log_score = -sum(log(fit$cpo$cpo)))
```

     failures log_score 
       0.0000  522.0003 

Six weights have PIT values below 0.01 or above 0.99: three of rat 3’s,
whose weights at 8 and 36 days are low for its line and at 29 days high,
and single weights of rats 4, 9 and 15. Rat 9’s weight at 29 days is
higher than the model predicts from its other weights. No CPO failed.

INLA computes the CPOs from the fit to all the data. `inla.cpo` refits
the model without each observation whose CPO failed, or, with
`force = TRUE`, without each observation in turn. In R-INLA’s official
build `inla.cpo` refits nothing in the default compact mode (a bug fixed
in the forked build), so here the refits start from a fit in classic
mode:

``` r
fit_classic <- inla(formula, data = rats, control.family = noise, control.fixed = fixed,
                    control.compute = list(cpo = TRUE), inla.mode = "classic")
refit <- inla.cpo(fit_classic, force = TRUE, verbose = FALSE)
c(log_score = -sum(log(refit$cpo$cpo)), largest_change = max(abs(log(refit$cpo$cpo) - log(fit$cpo$cpo))))
```

         log_score largest_change 
       524.2170004      0.9657203 

The refits change the logarithmic score by less than 2.5, and no log CPO
by more than 1: for this Gaussian model the CPOs computed from the full
fit are good approximations.

## Checking groups: node-splitting

`inla.cut(fit, "rat")` splits the data by rat: for each rat it refits
the model without that rat’s weights, and to that rat’s weights alone
with the first refit’s posterior of the hyperparameters as their prior
(`control.update`), and returns the conflict p-values (Ferkingstad et
al. 2017):

``` r
conflict <- inla.cut(fit, "rat")
data.frame(rat = 1:30, p = round(conflict, 4))[order(conflict)[1:5], ]
```

       rat      p
    9    9 0.0025
    25  25 0.0161
    2    2 0.0450
    15  15 0.0581
    4    4 0.1051

With 30 p-values some are small by chance. The procedure of Benjamini
and Hochberg (1995) controls the false discovery rate at $q$: order the
p-values, $p_{(1)} \leq \cdots \leq p_{(m)}$, and flag those up to the
largest $k$ with $p_{(k)} \leq qk/m$:

``` r
ordered <- data.frame(rank = 1:30, p = sort(conflict), rat = order(conflict))
ggplot(ordered, aes(rank / 30, p)) +
    geom_point() +
    geom_abline(slope = 0.1, intercept = 0, linetype = "dashed") +
    geom_text(aes(label = rat), data = ordered[1:3, ], nudge_x = 0.03, size = 3) +
    labs(x = "rank of the p-value divided by 30", y = "conflict p-value") +
    theme_minimal()
```

<div id="fig-conflict">

![](11_model_criticism_files/figure-commonmark/fig-conflict-1.svg)

Figure 2: Ordered conflict p-values of the rats, and the line of the
Benjamini-Hochberg procedure at a false discovery rate of 0.1.

</div>

``` r
m <- length(conflict)
k <- max(c(0, which(sort(conflict) <= 0.1 * seq_len(m) / m)))
order(conflict)[seq_len(k)]
```

    [1] 9

Rat 9 has the smallest p-value, about 0.003, and is the only rat in
conflict with the others at a false discovery rate of 0.1, as
Ferkingstad et al. (2017) found. The heaviest rat at 8 days, it gains 65
g between 22 and 29 days, against 45 g on average, and then only 26 g:
its weights do not follow a line as the others’ do. Rat 3, three of
whose weights the PIT values flagged, does not conflict with the others
as a whole: its line is like theirs, and only its weights scatter about
it.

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
comparison, with their conflict p-values.

``` r
source("../../rinla_builds.R")
official_fits <- list(rats = fit)
write_rinla_results(official_fits, "official")
jsonlite::write_json(list(official = unname(conflict)), "results_conflict.json", digits = I(17), pretty = TRUE)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(rats) {
    wishart <- list(theta1 = list(prior = "wishart2d", param = c(3, 200, 0.2, 0)))
    formula <- weight ~ day + f(rat, model = "iid2d", n = 60, hyper = wishart) + f(slope, day, copy = "rat")
    noise <- list(hyper = list(prec = list(prior = "loggamma", param = c(0.001, 0.001))))
    fixed <- list(prec.intercept = 1e-6, prec = 1e-6)
    fit <- inla(formula, data = rats, control.family = noise, control.fixed = fixed,
                control.compute = list(cpo = TRUE))
    refit <- inla.cpo(fit, force = TRUE, verbose = FALSE)
    list(fits = list(rats = fit), conflict = inla.cut(fit, "rat"), log_score = -sum(log(refit$cpo$cpo)),
         build = rinla_build())
}, rats = rats[, c("rat", "day", "weight", "slope")])
write_rinla_results(forked$fits, "fixes", info = forked$build)
jsonlite::write_json(list(official = unname(conflict), fixes = unname(forked$conflict)), "results_conflict.json",
                     digits = I(17), pretty = TRUE)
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
the forked build’s posterior standard deviations, and the largest
difference of the conflict p-values:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
a <- official_fits$rats
b <- forked$fits$rats
knitr::kable(data.frame(
    quantity = c("log marginal likelihood", "fixed effects (sd)", "hyperparameters (sd)", "conflict p-values"),
    difference = sprintf("%.1e", c(a$mlik[1, 1] - b$mlik[1, 1], largest(a$summary.fixed, b$summary.fixed),
                                   largest(a$summary.hyperpar, b$summary.hyperpar), max(abs(conflict - forked$conflict))))))
```

| quantity                | difference |
|:------------------------|:-----------|
| log marginal likelihood | -4.3e-01   |
| fixed effects (sd)      | 1.8e-02    |
| hyperparameters (sd)    | 4.1e-01    |
| conflict p-values       | 8.0e-02    |

In the forked build `inla.cpo` refits the observations in compact mode
too, with a logarithmic score of:

``` r
forked$log_score
```

    [1] 524.6568

The official build’s fit differs from the forked one by 0.41 posterior
standard deviations in the hyperparameters and by 0.43 in the log
marginal likelihood, and its conflict p-values by up to 0.08. For
Gaussian data R-INLA computes the log posterior of the hyperparameters
from the likelihood’s expansion about zero, whose terms cancel and lose
digits. With them, the official program’s optimiser does not find the
mode of the hyperparameters accurately enough, and falls back on a
“stupid” local search, whose step it grows only once ([R-INLA bug
111](https://github.com/ecorecipes/r-inla/tree/fix/111-stupid-search-counter)).
The fix of that log posterior, which takes the log densities at the
mode, the same in exact arithmetic ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
lets the forked build’s optimiser find the mode without the local
search. As refits with the official program plus fix 111, and with
earlier forks, show, fix 111 changes the fit by 0.23 posterior standard
deviations and the p-values by up to 0.08, and fix 131 then changes the
fit by 0.8 posterior standard deviations, the log marginal likelihood by
0.36 and the p-values by up to 0.02. In the refits of each rat alone,
`control.update` gives the hyperparameters the posterior of the refit
without that rat as their prior, to which the official build adds the
Jacobian of the Wishart prior ([R-INLA bug
129](https://github.com/ecorecipes/r-inla/tree/fix/129-update-prior-keeps-wishart-jacobian)):
its fix changes the p-values by up to 0.004. The program’s other fixes
change the fit by 0.024 posterior standard deviations and the p-values
by up to 0.003. The fix of `inla.cut`’s degrees of freedom ([R-INLA bug
097](https://github.com/ecorecipes/r-inla/tree/fix/097-inla-cut-df)), in
the forked R package, changes nothing here: its two rules keep the same
eigenvalues of $\boldsymbol\Sigma_j$. That of `inla.cpo` in compact mode
([R-INLA bug
095](https://github.com/ecorecipes/r-inla/tree/fix/095-inla-cpo-compact-mode))
lets the forked build refit the CPOs from the compact fit, with the
logarithmic score above.

## Summary

In this vignette we:

1.  Read the weights of 30 rats, and fitted a model of growth with
    correlated random intercepts and slopes (`iid2d` and a copy) and a
    Wishart prior.
2.  Checked single observations by their PIT values, and refitted their
    CPOs with `inla.cpo`.
3.  Checked each rat for conflict with the others by node-splitting with
    `inla.cut`, and controlled the false discovery rate of the 30 tests.
4.  Refitted the model with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-benjamini1995controlling" class="csl-entry">

Benjamini, Yoav, and Yosef Hochberg. 1995. “Controlling the False
Discovery Rate: A Practical and Powerful Approach to Multiple Testing.”
*Journal of the Royal Statistical Society: Series B (Methodological)* 57
(1): 289–300. <https://doi.org/10.1111/j.2517-6161.1995.tb02031.x>.

</div>

<div id="ref-ferkingstad2017fast" class="csl-entry">

Ferkingstad, Egil, Leonhard Held, and Håvard Rue. 2017. “Fast and
Accurate Bayesian Model Criticism and Conflict Diagnostics Using
R-INLA.” *Stat* 6 (1): 331–44. <https://doi.org/10.1002/sta4.163>.

</div>

<div id="ref-gelfand1990illustration" class="csl-entry">

Gelfand, Alan E., Susan E. Hills, Amy Racine-Poon, and Adrian F. M.
Smith. 1990. “Illustration of Bayesian Inference in Normal Data Models
Using Gibbs Sampling.” *Journal of the American Statistical Association*
85 (412): 972–85. <https://doi.org/10.1080/01621459.1990.10474968>.

</div>

<div id="ref-goudie2020multibugs" class="csl-entry">

Goudie, Robert J. B., Rebecca M. Turner, Daniela De Angelis, and Andrew
Thomas. 2020. “MultiBUGS: A Parallel Implementation of the BUGS Modeling
Framework for Faster Bayesian Inference.” *Journal of Statistical
Software* 95 (7): 1–20. <https://doi.org/10.18637/jss.v095.i07>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

</div>

<div id="ref-lunn2000winbugs" class="csl-entry">

Lunn, David J., Andrew Thomas, Nicky Best, and David Spiegelhalter.
2000. “WinBUGS - a Bayesian Modelling Framework: Concepts, Structure,
and Extensibility.” *Statistics and Computing* 10 (4): 325–37.
<https://doi.org/10.1023/A:1008929526011>.

</div>

<div id="ref-marshall2007identifying" class="csl-entry">

Marshall, E. C., and D. J. Spiegelhalter. 2007. “Identifying Outliers in
Bayesian Hierarchical Models: A Simulation-Based Approach.” *Bayesian
Analysis* 2 (2): 409–44. <https://doi.org/10.1214/07-BA218>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-presanis2013conflict" class="csl-entry">

Presanis, Anne M., David Ohlssen, David J. Spiegelhalter, and Daniela De
Angelis. 2013. “Conflict Diagnostics in Directed Acyclic Graphs, with
Applications in Bayesian Evidence Synthesis.” *Statistical Science* 28
(3): 376–97. <https://doi.org/10.1214/13-STS426>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
