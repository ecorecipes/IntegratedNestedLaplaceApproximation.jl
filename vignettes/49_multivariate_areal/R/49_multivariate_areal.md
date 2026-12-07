# Multivariate CAR and shared component models
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Multivariate CAR models as user-defined latent
    models](#multivariate-car-models-as-user-defined-latent-models)
  - [The M-model](#the-m-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Hyperparameters](#hyperparameters)
  - [Model comparison](#model-comparison)
  - [Relative risks](#relative-risks)
- [A shared component model](#a-shared-component-model)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

When several diseases, or one disease in several periods, are mapped on
the same areas, their spatial patterns are often alike, and a joint
model borrows strength between them. A **multivariate conditional
autoregression** (MCAR) gives the $k$ spatial effects
$\phi = (\phi_1^\top, \dots, \phi_k^\top)^\top$ on $n$ areas the
precision matrix

$$Q = \Lambda^{-1} \otimes (D - \alpha W),$$

where $W$ is the adjacency matrix of the areas, $D$ the diagonal matrix
of their numbers of neighbours, $\alpha$ a spatial autocorrelation, and
$\Lambda$ the $k \times k$ covariance matrix between the effects, with
precisions $\tau_j$ and correlations $\rho_{jl}$ (Gelfand 2003; Jin et
al. 2005). Four models are fitted here; the last, the M-model of
Botella-Rocamora et al. (2015), is introduced below:

| Model | $\alpha$ | $\Lambda$ |
|:---|:---|:---|
| independent intrinsic MCAR (IIMCAR) | 1 | diagonal |
| intrinsic MCAR (IMCAR) | 1 | any, with a Wishart prior on $\Lambda^{-1}$ |
| proper MCAR (PMCAR) | in $(0, 1)$ | any, with a Wishart prior on $\Lambda^{-1}$ |
| M-model | one per outcome, in $(0, 1)$ | $M^\top M$, with a Wishart prior on its inverse |

A **shared component** model (Knorr-Held and Best 2001) instead splits
each effect into a component common to the outcomes, scaled differently
in each, and a specific one: for two outcomes,

$$\log \theta_{1i} = \alpha_1 + \psi_i + \phi_{1i}, \qquad
\log \theta_{2i} = \alpha_2 + \beta\, \psi_i + \phi_{2i}.$$

The vignette follows Palmí-Perales et al. (2021a), whose INLAMSM package
(Palmí-Perales et al. 2021b) implements the MCAR models and the M-model
as user-defined latent models, and Knorr-Held and Best (2001). The data
are the sudden infant deaths in the counties of North Carolina in
1974–78 and 1979–84 (Symons et al. 1983; Cressie and Chan 1989), from
spData (Bivand et al. 2026), with the two periods treated as two
outcomes, as in INLAMSM’s example. The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et
al. 2026), in R (R Core Team 2026), with figures drawn by ggplot2
(Wickham 2016) and sf (Pebesma 2018). The [Julia
vignette](../49_multivariate_areal.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl (Frost 2026).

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
internal online optimisations. These settings make its results
reproducible: by default it runs in parallel and tunes some of its
routines by timing them, so that the last digits of its results vary
from run to run, apart from a tuning step at start-up that R-INLA always
times. TAUCS also avoids the expired evaluation licence of R-INLA’s
default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

For each of the 100 counties, the data have the numbers of births
(`BIR74`, `BIR79`) and of sudden infant deaths (`SID74`, `SID79`) in the
two periods. Two counties are neighbours if they share a boundary point.
The expected counts apply each period’s state-wide rate to the county’s
births, and the two periods are stacked, one row per county and period:

``` r
sids <- read.csv("../sids.csv")
edges <- read.csv("../sids_graph.csv")
n <- nrow(sids)
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(n, n))
d <- data.frame(OBS = c(sids$SID74, sids$SID79), PERIOD = rep(c("74", "79"), each = n),
                EXP = c(sids$BIR74 * (sum(sids$SID74) / sum(sids$BIR74)),
                        sids$BIR79 * (sum(sids$SID79) / sum(sids$BIR79))),
                idx = seq_len(2 * n))
d$SIR <- d$OBS / d$EXP
c(counties = n, neighbours = mean(rowSums(W)), deaths74 = sum(sids$SID74), deaths79 = sum(sids$SID79))
```

      counties neighbours   deaths74   deaths79 
         100.0        4.9      667.0      836.0 

``` r
boundaries <- read.csv("../nc_map.csv")
counties <- st_sfc(lapply(split(boundaries, boundaries$county), function(b) {
    st_multipolygon(lapply(split(b, b$part), function(p) lapply(split(p, p$ring), function(r) cbind(r$x, r$y))))
}))
period_maps <- function(values, title) {
    m <- st_sf(period = rep(c("1974-78", "1979-84"), each = n), value = values, geometry = rep(counties, 2))
    ggplot(m) +
        geom_sf(aes(fill = value), colour = "white", linewidth = 0.1) +
        scale_fill_viridis_c(name = title) +
        facet_wrap(~period) +
        theme_void()
}
period_maps(d$SIR, "SIR")
```

<div id="fig-sir">

![](49_multivariate_areal_files/figure-commonmark/fig-sir-1.png)

Figure 1: Standardised incidence ratios of sudden infant death in the
counties of North Carolina in the two periods.

</div>

## The model

### Multivariate CAR models as user-defined latent models

R-INLA has no MCAR model of its own: INLAMSM writes them as `rgeneric`
models, R functions that return the precision matrix and the prior of
the hyperparameters, which R-INLA calls during the fit (Palmí-Perales et
al. 2021a). The function below is written from the models’ definitions.

The internal hyperparameters are $\operatorname{logit}\alpha$ (PMCAR),
then $\log \tau_j$, then $\operatorname{logit}((\rho_{jl} + 1)/2)$ for
the lower triangle of $\Lambda$ by columns, all starting at 0. As in
INLAMSM, the IIMCAR model has uniform priors on the standard deviations
$\tau_j^{-1/2}$, and the others a Wishart prior on $\Lambda^{-1}$, with
$2k + 1$ (IMCAR) or $k$ (PMCAR) degrees of freedom and scale $I_k$,
times the Jacobian of the map from $\theta$; $\alpha$ has a uniform
prior. The graph has every entry that $Q$ can make nonzero, also those
between the outcomes, which are zero at the initial values. R-INLA
computes the log normalising constants, as `log.norm.const` returns
`numeric(0)`:

``` r
## `k`, `W` and `type` are given to inla.rgeneric.define. The function runs
## in a separate R process, so everything it uses is defined inside it.
mcar <- function(cmd = c("graph", "Q", "mu", "initial", "log.norm.const", "log.prior", "quit"),
                 theta = NULL) {
    proper <- type == "PMCAR"
    nrho <- if (type == "IIMCAR") 0 else k * (k - 1) / 2
    initial <- function() rep(0, proper + k + nrho)
    parameters <- function() {
        alpha <- if (proper) 1 / (1 + exp(-theta[1])) else 1
        log_tau <- theta[proper + seq_len(k)]
        z <- theta[proper + k + seq_len(nrho)]
        R <- diag(k)
        if (nrho > 0) {
            R[lower.tri(R)] <- 2 / (1 + exp(-z)) - 1
            R[upper.tri(R)] <- t(R)[upper.tri(R)]
        }
        sd <- exp(-log_tau / 2)
        list(alpha = alpha, log_tau = log_tau, z = z, precision = solve(R * outer(sd, sd)))
    }
    graph <- function() kronecker(if (type == "IIMCAR") diag(k) else matrix(1, k, k), Matrix::Diagonal(nrow(W)) + W)
    Q <- function() {
        p <- parameters()
        kronecker(p$precision, Matrix::Diagonal(nrow(W), Matrix::rowSums(W)) - p$alpha * W)
    }
    mu <- function() numeric(0)
    log.norm.const <- function() numeric(0)
    log.prior <- function() {
        p <- parameters()
        if (type == "IIMCAR") return(sum(-p$log_tau / 2 - log(2)))
        nu <- if (proper) k else 2 * k + 1
        P <- p$precision
        log_wishart <- ((nu - k - 1) * as.numeric(determinant(P)$modulus) - sum(diag(P)) - nu * k * log(2)) / 2 -
            k * (k - 1) / 4 * log(pi) - sum(lgamma((nu + 1 - seq_len(k)) / 2))
        value <- log_wishart + sum(p$log_tau) + sum(log(2) - p$z - 2 * log1p(exp(-p$z)))
        if (proper) value <- value - theta[1] - 2 * log1p(exp(-theta[1]))
        value
    }
    quit <- function() invisible()
    if (!length(theta)) theta <- initial()
    do.call(match.arg(cmd), args = list())
}
```

The intrinsic models need a sum-to-zero constraint for each outcome, as
`extraconstr`, since each period has its own intercept.

### The M-model

The M-model (Botella-Rocamora et al. 2015) builds the effects from $k$
independent spatial processes, the columns of an $n \times k$ matrix
$\Theta$, here proper CARs $\theta_j$ with precision matrices
$D - \alpha_j W$ and their own autocorrelations $\alpha_j$, mixed by a
$k \times k$ matrix $M$: $\Phi = \Theta M$. The effects then have
precision matrix

$$Q = (M^{-1} \otimes I_n)\, \operatorname{diag}(D - \alpha_1 W, \dots, D - \alpha_k W)\, (M^{-\top} \otimes I_n),$$

and $\Sigma = M^\top M$ is the covariance matrix between the outcomes.
The hyperparameters are $\operatorname{logit}\alpha_j$, starting at 0,
and the entries of $M$ by columns, starting at $I_k$. As in INLAMSM, the
$\alpha_j$ have uniform priors. INLAMSM gives $\Sigma$ a Wishart prior
with $k$ degrees of freedom, whose density grows without bound as $M$
approaches a singular matrix, where the outcomes’ effects are perfectly
correlated. The posterior is then improper, and R-INLA’s fit to these
data ends near such a matrix. Here $\Sigma^{-1}$ has the IMCAR’s prior
instead, a Wishart prior with $2k + 1$ degrees of freedom and scale
$I_k$, whose density vanishes there. $M$ itself is not identified:
changing the sign of a row of $M$, or swapping two rows together with
their $\alpha_j$, gives the same model, so its posterior has several
modes. INLA approximates the one it reaches from $M = I_k$, and only
$\Sigma$ and the $\alpha_j$ are interpreted:

``` r
mmodel <- function(cmd = c("graph", "Q", "mu", "initial", "log.norm.const", "log.prior", "quit"),
                   theta = NULL) {
    initial <- function() c(rep(0, k), as.vector(diag(k)))
    parameters <- function() list(alpha = 1 / (1 + exp(-theta[seq_len(k)])), M = matrix(theta[-seq_len(k)], k, k))
    graph <- function() kronecker(matrix(1, k, k), Matrix::Diagonal(nrow(W)) + W)
    Q <- function() {
        p <- parameters()
        Minv <- kronecker(solve(p$M), Matrix::Diagonal(nrow(W)))
        D <- Matrix::Diagonal(nrow(W), Matrix::rowSums(W))
        Minv %*% Matrix::bdiag(lapply(p$alpha, function(a) D - a * W)) %*% Matrix::t(Minv)
    }
    mu <- function() numeric(0)
    log.norm.const <- function() numeric(0)
    log.prior <- function() {
        p <- parameters()
        P <- solve(crossprod(p$M))
        nu <- 2 * k + 1
        z <- theta[seq_len(k)]
        log_wishart <- ((nu - k - 1) * as.numeric(determinant(P)$modulus) - sum(diag(P)) - nu * k * log(2)) / 2 -
            k * (k - 1) / 4 * log(pi) - sum(lgamma((nu + 1 - seq_len(k)) / 2))
        sum(-z - 2 * log1p(exp(-z))) + log_wishart
    }
    quit <- function() invisible()
    if (!length(theta)) theta <- initial()
    do.call(match.arg(cmd), args = list())
}
```

Its effects have no constraints: proper CARs are not intrinsic.

## Fitting the model

``` r
k <- 2
constraints <- list(A = as.matrix(kronecker(Diagonal(k), Matrix(1, nrow = 1, ncol = n))), e = rep(0, k))
fit_mcar <- function(type) {
    model <- inla.rgeneric.define(mcar, k = k, W = W, type = type)
    extra <- if (type == "PMCAR") NULL else constraints
    inla(OBS ~ 0 + PERIOD + f(idx, model = model, extraconstr = extra), data = d, E = EXP, family = "poisson",
         control.predictor = list(compute = TRUE), control.compute = list(dic = TRUE, waic = TRUE))
}
fits <- lapply(c(IIMCAR = "IIMCAR", IMCAR = "IMCAR", PMCAR = "PMCAR"), fit_mcar)
summary(fits$IMCAR)
```

    Time used:
        Pre = 0.378, Running = 1.89, Post = 0.036, Total = 2.31 
    Fixed effects:
               mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    PERIOD74 -0.069 0.055     -0.178   -0.069      0.036 -0.069   0
    PERIOD79 -0.019 0.046     -0.109   -0.019      0.069 -0.019   0

    Random effects:
      Name    Model
        idx RGeneric2

    Model hyperparameters:
                   mean    sd 0.025quant 0.5quant 0.975quant  mode
    Theta1 for idx 0.88 0.320      0.254    0.878       1.51 0.871
    Theta2 for idx 1.37 0.335      0.712    1.372       2.03 1.372
    Theta3 for idx 1.00 0.459      0.105    1.000       1.91 0.990

    Deviance Information Criterion (DIC) ...............: 904.27
    Deviance Information Criterion (DIC, saturated) ....: 266.56
    Effective number of parameters .....................: 63.75

    Watanabe-Akaike information criterion (WAIC) ...: 906.06
    Effective number of parameters .................: 51.76

    Marginal log-Likelihood:  -483.49 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

The M-model is fitted in the same way:

``` r
fit_M <- inla(OBS ~ 0 + PERIOD + f(idx, model = inla.rgeneric.define(mmodel, k = k, W = W)), data = d, E = EXP,
              family = "poisson", control.predictor = list(compute = TRUE),
              control.compute = list(dic = TRUE, waic = TRUE))
fit_M$summary.hyperpar
```

                         mean        sd  0.025quant   0.5quant 0.975quant
    Theta1 for idx  2.4938020 2.6976771 -2.60803077  2.4256040  8.0059231
    Theta2 for idx -0.4754095 2.3314705 -5.21529760 -0.4246850  3.9604688
    Theta3 for idx  0.7581673 0.1706120  0.41917695  0.7592266  1.0909463
    Theta4 for idx -0.1687525 0.3179230 -0.79243430 -0.1695107  0.4593436
    Theta5 for idx  0.3638218 0.1981237 -0.03051525  0.3652841  0.7495680
    Theta6 for idx  0.4724979 0.1784363  0.12513831  0.4711629  0.8277010
                         mode
    Theta1 for idx  2.1221379
    Theta2 for idx -0.2012274
    Theta3 for idx  0.7636801
    Theta4 for idx -0.1726577
    Theta5 for idx  0.3714402
    Theta6 for idx  0.4655467

## Results

### Hyperparameters

The hyperparameters are reported on their internal scale. Transforming
their marginals gives the precisions, the correlation between the
periods and the spatial autocorrelation $\alpha$:

``` r
natural <- function(f, type) {
    transforms <- c(if (type == "PMCAR") list(alpha = function(x) 1 / (1 + exp(-x))),
                    list(tau74 = exp, tau79 = exp),
                    if (type != "IIMCAR") list(rho = function(x) 2 / (1 + exp(-x)) - 1))
    out <- t(mapply(function(g, m) unlist(inla.zmarginal(inla.tmarginal(g, m), silent = TRUE)),
                    transforms, f$marginals.hyperpar[seq_along(transforms)]))
    out[, c("mean", "sd", "quant0.025", "quant0.975")]
}
natural(fits$IMCAR, "IMCAR")
```

              mean        sd quant0.025 quant0.975
    tau74 2.535909 0.8295752 1.29447004  4.5237803
    tau79 4.166066 1.4209110 2.04621465  7.5733826
    rho   0.445173 0.1769805 0.05594827  0.7405432

``` r
natural(fits$PMCAR, "PMCAR")
```

               mean        sd quant0.025 quant0.975
    alpha 0.8215950 0.1110425 0.54234971  0.9647705
    tau74 1.6104586 0.4942688 0.85964679  2.7857666
    tau79 3.0036614 0.9987987 1.51639640  5.4032321
    rho   0.4107635 0.1705953 0.04153014  0.7025831

In both correlated models the spatial effects of the two periods are
positively correlated, $\rho$ about 0.45 (IMCAR) and 0.41 (PMCAR),
though the 95% intervals are wide, from about 0.05 to 0.74. The effects
vary more in 1974–78 than in 1979–84, whose precision is higher. The
PMCAR’s spatial autocorrelation $\alpha$, 0.82 (0.54 to 0.96), is high
but below the intrinsic models’ 1.

The M-model’s autocorrelations are transformed in the same way. Its
correlation between the periods is a function of the four entries of
$M$, so it needs their joint posterior, as other functions of several
parameters do (Gómez-Rubio and Palmí-Perales 2019). It is computed from
draws from INLA’s approximation to the joint posterior of the
hyperparameters:

``` r
alphas <- t(sapply(fit_M$marginals.hyperpar[1:2], function(m) {
    unlist(inla.zmarginal(inla.tmarginal(function(x) 1 / (1 + exp(-x)), m), silent = TRUE))
}))[, c("mean", "sd", "quant0.025", "quant0.975")]
rownames(alphas) <- c("alpha1", "alpha2")
set.seed(49)
theta <- inla.hyperpar.sample(4000, fit_M, intern = TRUE)
rho <- apply(theta[, 3:6], 1, function(m) {
    S <- crossprod(matrix(m, 2, 2))
    S[1, 2] / sqrt(S[1, 1] * S[2, 2])
})
rbind(alphas, rho = c(mean(rho), sd(rho), quantile(rho, c(0.025, 0.975))))
```

                mean        sd   quant0.025 quant0.975
    alpha1 0.7794455 0.2776809  0.072372479  0.9997400
    alpha2 0.4399944 0.3312321  0.005250303  0.9805090
    rho    0.4055723 0.2427752 -0.172166287  0.7718515

The data say little about the M-model’s autocorrelations: the intervals
of $\alpha_1$ and $\alpha_2$ cover most of $(0, 1)$. Its correlation
between the periods, 0.41 (−0.17 to 0.77), agrees with the MCAR models’,
with a wider interval.

### Model comparison

``` r
t(sapply(c(fits, list("M-model" = fit_M)), function(f) c(DIC = f$dic$dic, WAIC = f$waic$waic)))
```

                 DIC     WAIC
    IIMCAR  908.9754 908.8980
    IMCAR   904.2718 906.0640
    PMCAR   907.9064 900.8669
    M-model 906.0510 898.5835

Both criteria prefer each correlated model to the independent one, by 1
to 10 points, but not the same one: the DIC prefers the IMCAR, the WAIC
the M-model and then the PMCAR. The differences between the correlated
models are a few points.

### Relative risks

The relative risks of the IMCAR model:

``` r
period_maps(fits$IMCAR$summary.fitted.values$mean, "risk")
```

<div id="fig-risk">

![](49_multivariate_areal_files/figure-commonmark/fig-risk-1.png)

Figure 2: Posterior mean of the relative risk of sudden infant death in
the two periods, from the IMCAR model.

</div>

The SIRs range from 0, in the 13 and 9 counties without deaths, to 4.7
in Anson county in 1974–78 and 3.1 in Scotland county in 1979–84. The
relative risks are much smoother, as the model shrinks each county’s SIR
towards those of its neighbours and of the other period. In 1974–78 the
risk is highest in the north-east and along the southern border, around
Anson county; in 1979–84 it is lower and more even, and highest along
the southern border.

## A shared component model

In the shared component model, a scaled intrinsic CAR $\psi$ (Besag et
al. 1991) enters the first period’s predictor, and a copy of it, scaled
by $\beta$, the second’s (`copy = "shared1"` with `fixed = FALSE`). Each
county and period also has an i.i.d. specific effect. The standard
deviations have penalised complexity (PC) priors, $P(\sigma > 1) = 0.01$
(Simpson et al. 2017):

``` r
d$shared1 <- c(seq_len(n), rep(NA, n))
d$shared2 <- c(rep(NA, n), seq_len(n))
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
formula_shared <- OBS ~ 0 + PERIOD + f(shared1, model = "besag", graph = W, scale.model = TRUE, hyper = pc) +
    f(shared2, copy = "shared1", fixed = FALSE) + f(idx, model = "iid", hyper = pc)
fit_shared <- inla(formula_shared, data = d, E = EXP, family = "poisson",
                   control.predictor = list(compute = TRUE), control.compute = list(dic = TRUE, waic = TRUE))
fit_shared$summary.hyperpar
```

                                mean         sd 0.025quant   0.5quant 0.975quant
    Precision for shared1  5.7420649  2.4411296  2.3593542  5.2870395 11.7806476
    Precision for idx     34.5820750 20.8824743 10.9311290 29.3892226 89.4880460
    Beta for shared2       0.6368371  0.1695798  0.3070175  0.6354683  0.9747072
                               mode
    Precision for shared1  4.480864
    Precision for idx     21.718093
    Beta for shared2       0.629702

``` r
c(DIC = fit_shared$dic$dic, WAIC = fit_shared$waic$waic)
```

         DIC     WAIC 
    904.6803 904.2937 

The shared component’s precision, 5.7 (2.4 to 11.8), is much lower than
that of the specific effects, 35 (11 to 89): most of the spatial
variation is common to the two periods. Its scale in 1979–84, $\beta$ =
0.64 (0.31 to 0.97), is below 1, so the common pattern is weaker in the
later period, as the MCAR models’ higher precision for 1979–84 also
showed. The model’s DIC, 904.7, is close to the IMCAR’s, and its WAIC,
904.3, between the IMCAR’s and the PMCAR’s.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of its bugs, listed with their fixes in [upstream
bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build that carries those
fixes. This section refits the models with the forked build, in a
separate R process, and names the fix behind each difference. The helper
`rinla_builds.R` finds the forked build through the environment
variables `INLA_FORK_LIB` and `INLA_FORK_CALL` (see the vignettes’
README), and writes the summaries of both builds’ fits for the Julia
vignette’s comparison.

``` r
source("../../rinla_builds.R")
results <- c(fits, list(M = fit_M, shared = fit_shared))
write_rinla_results(results, "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(d, W, mcar, mmodel, constraints, formula_shared) {
    k <- 2
    fit_mcar <- function(type) {
        model <- inla.rgeneric.define(mcar, k = k, W = W, type = type)
        extra <- if (type == "PMCAR") NULL else constraints
        inla(OBS ~ 0 + PERIOD + f(idx, model = model, extraconstr = extra), data = d, E = EXP, family = "poisson",
             control.predictor = list(compute = TRUE), control.compute = list(dic = TRUE, waic = TRUE))
    }
    fits <- lapply(c(IIMCAR = "IIMCAR", IMCAR = "IMCAR", PMCAR = "PMCAR"), fit_mcar)
    fit_M <- inla(OBS ~ 0 + PERIOD + f(idx, model = inla.rgeneric.define(mmodel, k = k, W = W)), data = d,
                  E = EXP, family = "poisson", control.predictor = list(compute = TRUE),
                  control.compute = list(dic = TRUE, waic = TRUE))
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    environment(formula_shared) <- environment()
    shared <- inla(formula_shared, data = d, E = EXP, family = "poisson", control.predictor = list(compute = TRUE),
                   control.compute = list(dic = TRUE, waic = TRUE))
    list(fits = c(fits, list(M = fit_M, shared = shared)), build = rinla_build())
}, d = d, W = W, mcar = mcar, mmodel = mmodel, constraints = constraints, formula_shared = formula_shared)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood,
the largest differences in the posterior means and standard deviations
of the fixed effects, of the hyperparameters and of the fitted values,
in units of the forked build’s posterior standard deviations, and the
differences in the DIC and the WAIC:

``` r
largest <- function(a, b) {
    keep <- b$sd > 0
    max(abs(as.matrix(a[keep, c("mean", "sd")]) - as.matrix(b[keep, c("mean", "sd")])) / b$sd[keep])
}
differences <- sapply(names(results), function(k) {
    a <- results[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar),
      "fitted values (sd)" = largest(a$summary.fitted.values, b$summary.fitted.values),
      "DIC" = a$dic$dic - b$dic$dic, "WAIC" = a$waic$waic - b$waic$waic)
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         |  IIMCAR |   IMCAR |    PMCAR |        M |   shared |
|:------------------------|--------:|--------:|---------:|---------:|---------:|
| log marginal likelihood | 2.4e-08 | 2.3e-07 |  3.3e-07 |  5.7e-08 | -1.2e-06 |
| fixed effects (sd)      | 5.3e-07 | 1.6e-06 |  1.5e-06 |  1.5e-06 |  1.5e-06 |
| hyperparameters (sd)    | 4.4e-06 | 2.0e-05 |  2.2e-05 |  3.3e-06 |  2.2e-05 |
| fitted values (sd)      | 7.9e-07 | 3.8e-06 |  4.1e-06 |  3.7e-06 |  4.2e-06 |
| DIC                     | 1.0e-05 | 8.4e-06 |  1.7e-05 | -3.4e-06 | -7.0e-06 |
| WAIC                    | 1.1e-05 | 2.6e-05 | -3.2e-06 | -5.0e-06 |  4.8e-05 |

The fits differ by at most $2.2 \times 10^{-5}$ posterior standard
deviations, and the log marginal likelihoods by at most
$1.2 \times 10^{-6}$. One fix explains them. The skewness correction of
the hyperparameters’ standard deviations starts one of its two
evaluations of the posterior of the hyperparameters from the latent
field that the other left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)):
the official program with that fix alone gives the forked build’s fits
to within $1.3 \times 10^{-7}$ posterior standard deviations, in the
fixed effects, whose variational Bayes correction the fix of [R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)
changes. All are far smaller than the posterior uncertainty.

## Summary

In this vignette we:

1.  Stacked two outcomes, sudden infant deaths in two periods, on the
    counties of North Carolina.
2.  Wrote three multivariate CAR models and the M-model as user-defined
    latent models, with their precision matrices and priors.
3.  Fitted them, and estimated the correlation between the periods’
    spatial patterns, for the M-model from draws of its hyperparameters.
4.  Compared them by DIC and WAIC, and mapped the relative risks.
5.  Fitted a shared component model with a scaled copy of a common
    spatial effect.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-besag1991bayesian" class="csl-entry">

Besag, Julian, Jeremy York, and Annie Mollié. 1991. “Bayesian Image
Restoration, with Two Applications in Spatial Statistics.” *Annals of
the Institute of Statistical Mathematics* 43 (1): 1–20.
<https://doi.org/10.1007/BF00116466>.

</div>

<div id="ref-bivand2026spdata" class="csl-entry">

Bivand, Roger, Jakub Nowosad, and Robin Lovelace. 2026. *spData:
Datasets for Spatial Analysis*.
<https://CRAN.R-project.org/package=spData>.

</div>

<div id="ref-botellarocamora2015unifying" class="csl-entry">

Botella-Rocamora, P., M. A. Martinez-Beneito, and S. Banerjee. 2015. “A
Unifying Modeling Framework for Highly Multivariate Disease Mapping.”
*Statistics in Medicine* 34 (9): 1548–59.
<https://doi.org/10.1002/sim.6423>.

</div>

<div id="ref-cressie1989spatial" class="csl-entry">

Cressie, Noel, and Ngai H. Chan. 1989. “Spatial Modeling of Regional
Variables.” *Journal of the American Statistical Association* 84 (406):
393–401. <https://doi.org/10.1080/01621459.1989.10478783>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-gelfand2003proper" class="csl-entry">

Gelfand, A. E. 2003. “Proper Multivariate Conditional Autoregressive
Models for Spatial Data Analysis.” *Biostatistics* 4 (1): 11–15.
<https://doi.org/10.1093/biostatistics/4.1.11>.

</div>

<div id="ref-gomezrubio2019multivariate" class="csl-entry">

Gómez-Rubio, Virgilio, and Francisco Palmí-Perales. 2019. “Multivariate
Posterior Inference for Spatial Models with the Integrated Nested
Laplace Approximation.” *Journal of the Royal Statistical Society Series
C: Applied Statistics* 68 (1): 199–215.
<https://doi.org/10.1111/rssc.12292>.

</div>

<div id="ref-jin2005generalized" class="csl-entry">

Jin, Xiaoping, Bradley P. Carlin, and Sudipto Banerjee. 2005.
“Generalized Hierarchical Multivariate CAR Models for Areal Data.”
*Biometrics* 61 (4): 950–61.
<https://doi.org/10.1111/j.1541-0420.2005.00359.x>.

</div>

<div id="ref-knorrheld2001shared" class="csl-entry">

Knorr-Held, Leonhard, and Nicola G. Best. 2001. “A Shared Component
Model for Detecting Joint and Selective Clustering of Two Diseases.”
*Journal of the Royal Statistical Society Series A: Statistics in
Society* 164 (1): 73–85. <https://doi.org/10.1111/1467-985X.00187>.

</div>

<div id="ref-palmiperales2021bayesian" class="csl-entry">

Palmí-Perales, Francisco, Virgilio Gómez-Rubio, and Miguel A.
Martinez-Beneito. 2021a. “Bayesian Multivariate Spatial Models for
Lattice Data with INLA.” *Journal of Statistical Software* 98 (2): 1–29.
<https://doi.org/10.18637/jss.v098.i02>.

</div>

<div id="ref-palmiperales2021inlamsm" class="csl-entry">

Palmí-Perales, Francisco, Virgilio Gómez-Rubio, and Miguel A.
Martinez-Beneito. 2021b. *INLAMSM: Multivariate Spatial Models with
INLA*. <https://CRAN.R-project.org/package=INLAMSM>.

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

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-symons1983clustering" class="csl-entry">

Symons, M. J., R. C. Grimson, and Y. C. Yuan. 1983. “Clustering of Rare
Events.” *Biometrics* 39 (1): 193–205.
<https://doi.org/10.2307/2530819>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
