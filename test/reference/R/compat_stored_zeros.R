## Models whose user matrices store explicit zeros, which R-INLA's graph keeps
## as edges (inla.as.sparse's zeros.rm = FALSE): deterministic R-INLA runs
## with DIC, WAIC and CPO, for comparisons to the last bit.
##   compat_zeros_generic2:   generic2, a tridiagonal Cmatrix with explicit
##                            zeros (one stored on one side only);
##   compat_zeros_generic3:   generic3, an rw1 structure and an identity with
##                            explicit zeros;
##   compat_zeros_slm:        slm with sparse X, W and Q.beta that store
##                            zeros, W row-standardised;
##   compat_zeros_slm_dense:  slm with dense X, W and Q.beta (their nonzeros),
##                            X's columns orthogonal, so that t(X) %*% X
##                            stores a zero.
##
## Usage (from the package root):
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript test/reference/R/compat_stored_zeros.R
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
set.seed(20261202)

## As compat_latent2.R: no latent marginals, and of each configuration only
## theta, its log posteriors and the mode.
compat_fit <- function(name, formula, data, description, extra = list()) {
    r <- golden_inla(formula, data = data, family = "poisson", control.compute = criteria)
    g <- golden_extract(r)
    g$marginals_random <- NULL
    g$configs$config <- lapply(g$configs$config, function(k)
        k[intersect(names(k), c("theta", "log_posterior", "log_posterior_orig", "mean"))])
    write_golden(paste0("compat_", name), inputs = c(list(data = as.list(data), formula = deparse(formula)), extra),
                 output = g, description = description)
}

m <- 12
C <- sparseMatrix(i = c(1:m, 1:(m - 1), 2:m, 1, 6, 4, 10, 2), j = c(1:m, 2:m, 1:(m - 1), 6, 1, 10, 4, 12),
                  x = c(rep(2.1, m), rep(-1, 2 * (m - 1)), 0, 0, 0, 0, 0), dims = c(m, m))
d <- data.frame(idx = rep(1:m, 3))
d$y <- rpois(nrow(d), exp(1.2 + 0.5 * sin(d$idx / 2)))
compat_fit("zeros_generic2", y ~ 1 + f(idx, model = "generic2", Cmatrix = C), d,
           "Poisson, generic2 with a tridiagonal Cmatrix (m = 12) storing zeros at (1, 6), (4, 10) and (2, 12)",
           list(C = golden_sparse(C)))

C1 <- sparseMatrix(i = c(1:m, 1:(m - 1)), j = c(1:m, 2:m),
                   x = c(1, rep(2, m - 2), 1, rep(-1, m - 1)), dims = c(m, m), symmetric = TRUE)
C2 <- sparseMatrix(i = c(1:m, 1, 8, 3, 12), j = c(1:m, 8, 1, 12, 3), x = c(rep(1, m), 0, 0, 0, 0), dims = c(m, m))
d <- data.frame(idx = rep(1:m, 3))
d$y <- rpois(nrow(d), exp(1 + 0.4 * cos(d$idx / 3)))
compat_fit("zeros_generic3", y ~ 1 + f(idx, model = "generic3", Cmatrix = list(C1, C2)), d,
           "Poisson, generic3 with an rw1 structure and an identity storing zeros at (1, 8) and (3, 12)",
           list(C1 = golden_sparse(C1), C2 = golden_sparse(C2)))

## slm on a 5 x 6 lattice, W the row-standardised adjacency.
nr <- 5
nc <- 6
n <- nr * nc
node <- function(i, j) i + (j - 1) * nr
down <- expand.grid(i = 1:(nr - 1), j = 1:nc)
right <- expand.grid(i = 1:nr, j = 1:(nc - 1))
from <- c(node(down$i, down$j), node(right$i, right$j))
to <- c(node(down$i + 1, down$j), node(right$i, right$j + 1))
A <- sparseMatrix(i = c(from, to), j = c(to, from), x = 1, dims = c(n, n))
deg <- rowSums(A)
W <- sparseMatrix(i = c(from, to, 1, 15, 7, 22), j = c(to, from, 15, 1, 22, 7),
                  x = c(1 / deg[from], 1 / deg[to], 0, 0, 0, 0), dims = c(n, n))
x2 <- round(runif(n), 3)
x2[3] <- 0
X <- sparseMatrix(i = c(1:n, 1:n), j = rep(1:2, each = n), x = c(round(rnorm(n), 3), x2), dims = c(n, 2))
Qb <- sparseMatrix(i = c(1, 2, 1), j = c(1, 2, 2), x = c(0.5, 0.25, 0), dims = c(2, 2))
d <- data.frame(idx = 1:n)
d$y <- rpois(n, exp(1 + 0.5 * sin(d$idx / 4)))
compat_fit("zeros_slm", y ~ 1 + f(idx, model = "slm", n = n + 2,
                                  args.slm = list(rho.min = -1, rho.max = 1, W = W, X = X, Q.beta = Qb)), d,
           "Poisson, slm on a 5 x 6 lattice with sparse X, W and Q.beta that store zeros",
           list(W = golden_sparse(W), X = golden_sparse(X), Qbeta = golden_sparse(Qb)))

## The same with dense matrices, which R reads by their nonzeros; X's columns
## are orthogonal, so that t(X) %*% X stores the zero of their product.
Wd <- as.matrix(W)
Xd <- cbind(rep(round(runif(n / 2), 3) + 0.5, each = 2), rep(c(1, -1), n / 2))
Qd <- diag(c(0.5, 0.25))
d <- data.frame(idx = 1:n)
d$y <- rpois(n, exp(0.8 + 0.4 * cos(d$idx / 5)))
compat_fit("zeros_slm_dense", y ~ 1 + f(idx, model = "slm", n = n + 2,
                                        args.slm = list(rho.min = -1, rho.max = 1, W = Wd, X = Xd, Q.beta = Qd)), d,
           "Poisson, slm on a 5 x 6 lattice with dense X (orthogonal columns), W and Q.beta",
           list(W = golden_matrix(Wd), X = golden_matrix(Xd), Qbeta = golden_matrix(Qd)))
