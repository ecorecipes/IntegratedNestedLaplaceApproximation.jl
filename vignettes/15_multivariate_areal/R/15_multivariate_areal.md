# Multivariate areal models with R-INLA: sudden infant deaths in North Carolina
Simon Frost

- [Multivariate CAR models](#multivariate-car-models)
- [Hyperparameters on their natural
  scales](#hyperparameters-on-their-natural-scales)

This is the R companion of the [Julia
vignette](../15_multivariate_areal.qmd), which fits the same models with
IntegratedNestedLaplaceApproximation.jl and compares the results.

The models are multivariate conditional autoregressive (CAR) models of
Palmí-Perales, Gómez-Rubio and Martinez-Beneito (2021), *Bayesian
multivariate spatial models for lattice data with INLA*, Journal of
Statistical Software 98(2)
([doi:10.18637/jss.v098.i02](https://doi.org/10.18637/jss.v098.i02)),
which the package [INLAMSM](https://github.com/becarioprecario/INLAMSM)
implements as R-INLA `rgeneric` latent effects: R functions that return
the precision matrix, the initial values and the prior of the
hyperparameters. The same models are written out here as `rgeneric`
functions (INLAMSM is not on CRAN), so that their parts can be compared
with the Julia vignette, where they are `UserLatent` models.

The data are the numbers of sudden infant deaths (`SID74`, `SID79`) and
of births (`BIR74`, `BIR79`) in the 100 counties of North Carolina in
1974–78 and 1979–84, from the spData package; two counties are
neighbours if they share a boundary. As in the paper, the expected
counts use the state-wide rate of each period.

``` r
source("../../common.R")
library(Matrix)
sids <- read.csv("../sids.csv")
edges <- read.csv("../sids_graph.csv")
n <- nrow(sids)
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(n, n))
d <- data.frame(OBS = c(sids$SID74, sids$SID79), PERIOD = rep(c("74", "79"), each = n),
                EXP = c(sids$BIR74 * (sum(sids$SID74) / sum(sids$BIR74)),
                        sids$BIR79 * (sum(sids$SID79) / sum(sids$BIR79))),
                idx = seq_len(2 * n))
c(counties = n, neighbours = mean(rowSums(W)), deaths74 = sum(sids$SID74), deaths79 = sum(sids$SID79))
```

      counties neighbours   deaths74   deaths79 
         100.0        4.9      667.0      836.0 

## Multivariate CAR models

Let $\phi = (\phi_{1}^\top, \dots, \phi_{k}^\top)^\top$ be $k$ spatial
effects on the $n$ counties, one for each outcome (here the $k = 2$
periods). The models have precision matrix

$$Q = \Lambda^{-1} \otimes (D - \alpha W),$$

where $W$ is the adjacency matrix, $D$ the diagonal matrix of numbers of
neighbours and $\Lambda$ the $k \times k$ covariance matrix between
outcomes, with marginal precisions $\tau_j$ and correlations
$\rho_{jl}$:

- independent intrinsic CAR (IIMCAR): $\alpha = 1$ and $\Lambda$
  diagonal, with uniform priors on the standard deviations
  $\tau_j^{-1/2}$;
- intrinsic multivariate CAR (IMCAR): $\alpha = 1$;
- proper multivariate CAR (PMCAR): $\alpha \in (0, 1)$ with a uniform
  prior.

For IMCAR and PMCAR, $\Lambda^{-1}$ has a Wishart prior with $2k + 1$
(IMCAR) or $k$ (PMCAR) degrees of freedom and scale $I_k$, evaluated at
the precisions and correlations, times the Jacobian of the map from the
internal hyperparameters $\theta$ to $(\tau_j, \rho_{jl})$, as in
INLAMSM. The internal hyperparameters are $\operatorname{logit}\alpha$
(PMCAR), then $\log \tau_j$, then
$\operatorname{logit}((\rho_{jl} + 1) / 2)$ for the lower triangle of
$\Lambda$ by columns; all start at 0. The intrinsic models have one
sum-to-zero constraint per outcome, given as `extraconstr`. INLA
computes the log normalising constants, as `log.norm.const` returns
`numeric(0)`.

``` r
## One rgeneric function for the three models: `k`, `W` and `type` (and
## `alpha_min`, `alpha_max` for the proper model) are given to
## inla.rgeneric.define. Everything it uses is defined inside it, as it runs
## in a separate R process.
mcar <- function(cmd = c("graph", "Q", "mu", "initial", "log.norm.const", "log.prior", "quit"),
                 theta = NULL) {
    proper <- type == "PMCAR"
    nrho <- if (type == "IIMCAR") 0 else k * (k - 1) / 2
    initial <- function() rep(0, proper + k + nrho)
    parameters <- function() {
        alpha <- if (proper) alpha_min + (alpha_max - alpha_min) / (1 + exp(-theta[1])) else 1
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
        val <- log_wishart + sum(p$log_tau) + sum(log(2) - p$z - 2 * log1p(exp(-p$z)))
        if (proper) val <- val - theta[1] - 2 * log1p(exp(-theta[1]))
        val
    }
    quit <- function() invisible()
    if (!length(theta)) theta <- initial()
    do.call(match.arg(cmd), args = list())
}
```

The models are fitted with an intercept for each period:

``` r
k <- 2
A <- as.matrix(kronecker(Diagonal(k), Matrix(1, nrow = 1, ncol = n)))
fit_mcar <- function(type) {
    model <- inla.rgeneric.define(mcar, k = k, W = W, type = type, alpha_min = 0, alpha_max = 1)
    constraints <- if (type == "PMCAR") NULL else list(A = A, e = rep(0, k))
    inla(OBS ~ 0 + PERIOD + f(idx, model = model, extraconstr = constraints), data = d, E = EXP,
         family = "poisson", control.predictor = list(compute = TRUE),
         control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
}
fits <- lapply(c(IIMCAR = "IIMCAR", IMCAR = "IMCAR", PMCAR = "PMCAR"), fit_mcar)
fits$IMCAR$summary.fixed
```

                    mean         sd 0.025quant    0.5quant 0.975quant        mode
    PERIOD74 -0.06941188 0.05470895 -0.1781986 -0.06888671 0.03642421 -0.06887335
    PERIOD79 -0.01940551 0.04550369 -0.1094317 -0.01913541 0.06908860 -0.01913262
                      kld
    PERIOD74 2.214517e-08
    PERIOD79 8.788868e-09

``` r
fits$IMCAR$summary.hyperpar
```

                        mean        sd 0.025quant  0.5quant 0.975quant      mode
    Theta1 for idx 0.8798132 0.3203672  0.2540965 0.8781107   1.515493 0.8709924
    Theta2 for idx 1.3716112 0.3350342  0.7115578 1.3717757   2.030710 1.3724555
    Theta3 for idx 1.0021588 0.4591244  0.1050762 0.9998395   1.912808 0.9901492

## Hyperparameters on their natural scales

`summary.hyperpar` reports the internal $\theta$; transforming their
marginals gives the precisions, the correlation between the periods and
the spatial autocorrelation $\alpha$:

``` r
natural <- function(f, type) {
    m <- f$marginals.hyperpar
    proper <- type == "PMCAR"
    fun <- c(if (proper) list(alpha = function(x) 1 / (1 + exp(-x))),
             list(tau74 = exp, tau79 = exp),
             if (type != "IIMCAR") list(rho = function(x) 2 / (1 + exp(-x)) - 1))
    out <- t(mapply(function(g, marginal) unlist(inla.zmarginal(inla.tmarginal(g, marginal), silent = TRUE)),
                    fun, m))
    out[, c("mean", "sd", "quant0.025", "quant0.5", "quant0.975")]
}
transformed <- mapply(natural, fits, names(fits), SIMPLIFY = FALSE)
transformed
```

    $IIMCAR
              mean        sd quant0.025 quant0.5 quant0.975
    tau74 2.261773 0.7796414   1.132111 2.124437   4.162572
    tau79 4.433110 1.8734730   1.917179 4.042907   9.156357

    $IMCAR
              mean        sd quant0.025  quant0.5 quant0.975
    tau74 2.535909 0.8295752 1.29447004 2.4038797  4.5237803
    tau79 4.166066 1.4209110 2.04621465 3.9398831  7.5733826
    rho   0.445173 0.1769805 0.05594827 0.4615749  0.7405432

    $PMCAR
               mean        sd quant0.025  quant0.5 quant0.975
    alpha 0.8215950 0.1110425 0.54234971 0.8461774  0.9647705
    tau74 1.6104586 0.4942688 0.85964679 1.5350812  2.7857666
    tau79 3.0036614 0.9987987 1.51639640 2.8423589  5.4032321
    rho   0.4107635 0.1705953 0.04153014 0.4241735  0.7025831

``` r
t(sapply(fits, function(f) c(DIC = f$dic$dic, WAIC = f$waic$waic)))
```

                DIC     WAIC
    IIMCAR 908.9754 908.8980
    IMCAR  904.2718 906.0640
    PMCAR  907.9064 900.8669

The spatial patterns of the two periods are positively correlated
($\rho \approx 0.4$), and both criteria prefer a correlated model to the
independent one (DIC the IMCAR, WAIC the PMCAR). The multivariate models
borrow strength between the periods:

``` r
rr <- sapply(fits[c("IIMCAR", "IMCAR")], function(f) f$summary.fitted.values$mean)
op <- par(mfrow = c(1, 2))
for (type in colnames(rr)) {
    plot(rr[1:n, type], rr[n + 1:n, type], xlab = "1974-78", ylab = "1979-84", main = type, log = "xy",
         xlim = range(rr), ylim = range(rr))
    abline(0, 1, col = "grey")
}
par(op)
```

<div id="fig-rr">

![](15_multivariate_areal_files/figure-commonmark/fig-rr-1.png)

Figure 1: Relative risks of the counties in 1974-78 and 1979-84:
posterior means under the independent (IIMCAR) and correlated (IMCAR)
intrinsic models.

</div>
