## slm with the "zero variance" of R-INLA's slm documentation
## (r-inla.org/doc/latent/slm-example.R): Gaussian observations of a large
## fixed precision, as deterministic R-INLA runs. R-INLA takes all-Gaussian
## data's log posterior at the mode with the fork's fix 131
## (https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits);
## its expansion about 0 loses the marginal likelihood's digits (43 nats at
## e^25 here, 4340 for the data times 10).
##
## slm_zero_variance, the model of R-INLA bug 131 (docs/src/upstream_fixes.md): a
## spatial lag model on a 10 x 10 rook grid, W row-standardised, rho in (-1, 1):
## * fixed_e20, fixed_e25 (y) and fixed_e25_x10 (10 y with tau / 100): rho
##   and tau fixed, each with the exact log marginal likelihood (a normal
##   density of y) at the hyperparameters as given (`exact`) and as Model.ini
##   holds them, to 7 significant digits (`exact_ini`);
## * free_e25: rho and tau estimated, with the documentation's priors;
## * queen_e25: the same on a queen grid, rho's bounds the reciprocals of the
##   smallest and largest eigenvalues of W, as the documentation takes them,
##   which R writes to Model.ini to 7 significant digits.
##
## Usage (from the package root):
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript test/reference/R/slm_zero_variance.R
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
set.seed(1)

k <- 10
n <- k^2
P <- bandSparse(k, k = c(-1, 1))
rook <- kronecker(Diagonal(k), P) + kronecker(P, Diagonal(k))
W <- rook / rowSums(rook)
X <- cbind(1, rnorm(n))
rho <- 0.5
tau <- 4
Qbeta <- Diagonal(2, 1e-4)
A <- solve(Diagonal(n) - rho * W)
y <- as.vector(A %*% (X %*% c(1, 0.2) + rnorm(n, sd = 1 / sqrt(tau))))

## The log density of y = x + e, x = (I - rho W)^-1 (X beta + eps), beta ~
## N(0, Qbeta^-1), eps ~ N(0, I/tau), e ~ N(0, I/prec).
exact <- function(y, W, X, rho, tau, prec) {
    A <- solve(Diagonal(nrow(W)) - rho * W)
    S <- as.matrix(A %*% (X %*% solve(Qbeta, t(X)) + Diagonal(nrow(W)) / tau) %*% t(A)) + diag(nrow(W)) / prec
    R <- chol(S)
    z <- backsolve(R, y, transpose = TRUE)
    -nrow(W) / 2 * log(2 * pi) - sum(log(diag(R))) - sum(z^2) / 2
}
## A number as R writes it to Model.ini with cat, and the program reads it back.
ini <- function(x) as.numeric(sprintf("%.7g", x))

fit <- function(y, W, X, rho.min, rho.max, hyper, log_prec) {
    n <- nrow(W)
    golden_inla(y ~ -1 + f(idx, model = "slm", hyper = hyper,
                           args.slm = list(rho.min = rho.min, rho.max = rho.max, W = W, X = X, Q.beta = Qbeta)),
                data = list(y = y, idx = 1:n), family = "gaussian",
                control.family = list(hyper = list(prec = list(initial = log_prec, fixed = TRUE))))
}
fixed_fit <- function(y, tau, log_prec) {
    rho_intern <- qlogis((rho + 1) / 2)
    hyper <- list(prec = list(initial = log(tau), fixed = TRUE), rho = list(initial = rho_intern, fixed = TRUE))
    r <- fit(y, W, X, -1, 1, hyper, log_prec)
    out <- golden_extract(r)
    out$exact <- exact(y, W, X, rho, tau, exp(log_prec))
    out$exact_ini <- exact(y, W, X, 2 * plogis(ini(rho_intern)) - 1, exp(ini(log(tau))), exp(ini(log_prec)))
    out
}
doc_hyper <- list(prec = list(prior = "loggamma", param = c(0.01, 0.01)),
                  rho = list(initial = 0, prior = "logitbeta", param = c(1, 1)))

output <- list(
    fixed_e20 = fixed_fit(y, tau, 20),
    fixed_e25 = fixed_fit(y, tau, 25),
    fixed_e25_x10 = fixed_fit(10 * y, tau / 100, 25),
    free_e25 = golden_extract(fit(y, W, X, -1, 1, doc_hyper, 25)))

## The queen grid: rook neighbours and diagonals, so that W's smallest
## eigenvalue is not -1.
D <- bandSparse(k, k = c(-1, 1))
queen <- rook + kronecker(D, D)
Wq <- queen / rowSums(queen)
e <- eigen(as.matrix(Wq), only.values = TRUE)$values
rho.min <- 1 / min(Re(e))
rho.max <- 1 / max(Re(e))
yq <- as.vector(solve(Diagonal(n) - 0.6 * Wq, X %*% c(1, 0.2) + rnorm(n, sd = 0.5)))
output$queen_e25 <- golden_extract(fit(yq, Wq, X, rho.min, rho.max, doc_hyper, 25))

write_golden("slm_zero_variance",
             inputs = list(y = y, X = golden_matrix(X), W = golden_sparse(W), Qbeta = golden_sparse(Qbeta),
                           rho = rho, tau = tau, yq = yq, Wq = golden_sparse(Wq),
                           rho_min = rho.min, rho_max = rho.max),
             output = output,
             description = paste("slm with Gaussian observations of fixed precision e^20 and e^25 (R-INLA bug 131):",
                                 "rho and tau fixed, with the exact log marginal likelihood; free; and a queen grid",
                                 "with rho's bounds from W's eigenvalues"))
