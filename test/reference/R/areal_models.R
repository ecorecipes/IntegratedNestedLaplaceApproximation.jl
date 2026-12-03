## Areal models of the vignettes 12-16: a type IV space-time interaction
## (generic0 with a Kronecker structure matrix, its rank deficiency and
## extraconstr) with the improper uniform prior on standard deviations (an
## expression: prior) and linear combinations from inla.make.lincombs; and
## bivariate intrinsic (IMCAR) and proper (PMCAR) multivariate CAR rgeneric
## models, whose correlation starts at zero, so that their graph() has
## entries that Q(initial) does not.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
set.seed(20261126)

## A 2 x 3 lattice of areas (rook neighbours), as edges i < j.
edges <- data.frame(i = c(1, 1, 2, 2, 3, 4, 5), j = c(2, 4, 3, 5, 6, 5, 6))
S <- 6
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(S, S))
Rs <- Diagonal(S, rowSums(W)) - W

## ---------------------------------------------------------------------------
## Besag + rw1 + type IV interaction, 6 areas x 5 years.
T <- 5
Dm <- diff(diag(T), differences = 1)
Rt <- t(Dm) %*% Dm
st <- data.frame(area = rep(1:S, T), year = rep(1:T, each = S), area.year = 1:(S * T),
                 E = round(runif(S * T, 20, 60), 1))
st$O <- rpois(S * T, st$E * exp(0.1 + 0.3 * sin(st$area) - 0.05 * st$year + rnorm(S * T, sd = 0.1)))
sdunif <- "expression:
  logdens = -log_precision / 2;
  return(logdens)"
hyper <- list(prec = list(prior = sdunif))
A <- rbind(kronecker(matrix(1, 1, T), diag(S))[-1, ], kronecker(diag(T), matrix(1, 1, S))[-1, ])
lc <- inla.make.lincombs("(Intercept)" = matrix(1, T, 1), year = diag(T))
r <- golden_inla(O ~ 1 + f(area, model = "besag", graph = W, scale.model = FALSE, constr = TRUE, hyper = hyper) +
                     f(year, model = "rw1", constr = TRUE, hyper = hyper) +
                     f(area.year, model = "generic0", Cmatrix = kronecker(Rt, Rs), rankdef = S + T - 1, constr = TRUE,
                       extraconstr = list(A = A, e = rep(0, nrow(A))), hyper = hyper),
                 data = st, family = "poisson", E = E, lincomb = lc)
write_golden("latent_spacetime_typeiv", inputs = list(data = as.list(st), edges = as.list(edges), S = S, T = T),
             output = golden_extract(r),
             description = paste("Poisson, besag + rw1 + type IV interaction (generic0, kronecker(Rt, Rs), rankdef,",
                                 "extraconstr) with expression: priors -log_precision/2, and inla.make.lincombs"))

## ---------------------------------------------------------------------------
## Bivariate multivariate CAR models as rgeneric (Palmí-Perales et al., 2021):
## Q = solve(Lambda) %x% (D - alpha W), Lambda with marginal precisions
## exp(theta) and correlation 2 / (1 + exp(-z)) - 1, a Wishart prior on
## solve(Lambda) (2k + 1 degrees of freedom for IMCAR, k for PMCAR) with the
## Jacobian of theta, a uniform prior on alpha; numerical normalising constant.
mcar <- function(cmd = c("graph", "Q", "mu", "initial", "log.norm.const", "log.prior", "quit"),
                 theta = NULL) {
    proper <- type == "PMCAR"
    nrho <- k * (k - 1) / 2
    initial <- function() rep(0, proper + k + nrho)
    parameters <- function() {
        alpha <- if (proper) 1 / (1 + exp(-theta[1])) else 1
        log_tau <- theta[proper + seq_len(k)]
        z <- theta[proper + k + seq_len(nrho)]
        R <- diag(k)
        R[lower.tri(R)] <- 2 / (1 + exp(-z)) - 1
        R[upper.tri(R)] <- t(R)[upper.tri(R)]
        sd <- exp(-log_tau / 2)
        list(alpha = alpha, log_tau = log_tau, z = z, precision = solve(R * outer(sd, sd)))
    }
    graph <- function() kronecker(matrix(1, k, k), Matrix::Diagonal(nrow(W)) + W)
    Q <- function() {
        p <- parameters()
        kronecker(p$precision, Matrix::Diagonal(nrow(W), Matrix::rowSums(W)) - p$alpha * W)
    }
    mu <- function() numeric(0)
    log.norm.const <- function() numeric(0)
    log.prior <- function() {
        p <- parameters()
        nu <- if (proper) k else 2 * k + 1
        P <- p$precision
        val <- ((nu - k - 1) * as.numeric(determinant(P)$modulus) - sum(diag(P)) - nu * k * log(2)) / 2 -
            k * (k - 1) / 4 * log(pi) - sum(lgamma((nu + 1 - seq_len(k)) / 2)) +
            sum(p$log_tau) + sum(log(2) - p$z - 2 * log1p(exp(-p$z)))
        if (proper) val <- val - theta[1] - 2 * log1p(exp(-theta[1]))
        val
    }
    quit <- function() invisible()
    if (!length(theta)) theta <- initial()
    do.call(match.arg(cmd), args = list())
}
k <- 2
u <- rnorm(S)
mc <- data.frame(idx = 1:(k * S), period = rep(c("a", "b"), each = S), E = round(runif(k * S, 10, 40), 1))
mc$O <- rpois(k * S, mc$E * exp(0.4 * c(u, 0.8 * u + 0.3 * rnorm(S))))
Ac <- as.matrix(kronecker(Diagonal(k), Matrix(1, nrow = 1, ncol = S)))
for (type in c("IMCAR", "PMCAR")) {
    model <- inla.rgeneric.define(mcar, k = k, W = W, type = type)
    constraints <- if (type == "IMCAR") list(A = Ac, e = rep(0, k)) else NULL
    r <- golden_inla(O ~ 0 + period + f(idx, model = model, extraconstr = constraints), data = mc,
                     family = "poisson", E = E)
    write_golden(paste0("latent_rgeneric_", tolower(type)), inputs = list(data = as.list(mc), edges = as.list(edges)),
                 output = golden_extract(r),
                 description = paste("Poisson, bivariate", type, "rgeneric with a full graph() and correlation",
                                     "starting at zero (numerical normalising constant)"))
}
