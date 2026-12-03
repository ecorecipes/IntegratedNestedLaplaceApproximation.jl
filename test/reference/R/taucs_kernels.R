## R-INLA's sparse Cholesky stages under smtp = "taucs" for a matrix whose
## factor has large supernodes (dense blocks of 20, 40 and 100 nodes joined
## through a dense separator of 30), so that TAUCS calls ArmPL's dpotrf,
## dtrsm and dsyrk on blocks of those sizes, and for one, two and three
## linear constraints (dpotrs, dgemv). All values are multiples of 1/16, so
## the reader rebuilds Q and the right-hand sides exactly: Q[i, j] =
## -((i + 3j) %% 5 + 1)/16 for neighbours i < j, and the diagonal 1 + (i %% 3)/4
## plus the row's absolute off-diagonal sum. Outputs: the reordering, the
## solves of L x = b, Lᵀ x = b and Q x = b, Q⁻¹ on the graph without and with
## the constraints, and the constrained log-determinants.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE, safe = FALSE)

blocks <- list(1:20, 21:60, 61:160)
separator <- 161:190
n <- 190
pairs <- do.call(rbind, c(lapply(blocks, function(b) {
    e <- expand.grid(i = b, j = c(b, separator))
    e[e$i < e$j, ]
}), list(subset(expand.grid(i = separator, j = separator), i < j))))
x <- -((pairs$i + 3 * pairs$j) %% 5 + 1) / 16
Q <- sparseMatrix(i = pairs$i, j = pairs$j, x = x, dims = c(n, n), symmetric = TRUE)
diag(Q) <- 1 + (seq_len(n) %% 3) / 4 + rowSums(abs(Q))
B <- outer(seq_len(n), 1:3, function(i, k) ((i * k) %% 7 - 3) / 4)
A <- rbind(rep(1, n), (seq_len(n) %% 4) - 1.5, as.numeric(seq_len(n) %in% blocks[[3]]))
e <- c(0, 1, -0.5)
constr <- function(k) list(A = A[seq_len(k), , drop = FALSE], e = e[seq_len(k)])
values <- function(S) {
    S <- as(as(S, "generalMatrix"), "TsparseMatrix")
    keep <- S@i <= S@j
    o <- order(S@j[keep], S@i[keep])
    S@x[keep][o]
}
write_golden("taucs_kernels",
             inputs = list(n = n, blocks = lapply(blocks, range), separator = range(separator)),
             output = list(
                 remap = inla.qreordering(Q, reordering = "metis")$reordering,
                 forward = golden_matrix(inla.qsolve(Q, B, reordering = "metis", method = "forward")),
                 backward = golden_matrix(inla.qsolve(Q, B, reordering = "metis", method = "backward")),
                 solve = golden_matrix(inla.qsolve(Q, B, reordering = "metis", method = "solve")),
                 qinv = values(inla.qinv(Q, reordering = "metis")),
                 qinv_constr = lapply(1:3, function(k) values(inla.qinv(Q, constr = constr(k), reordering = "metis"))),
                 logdet_constr = sapply(1:3, function(k) INLA:::inla.qlogdet(Q, constr = constr(k)))),
             description = "TAUCS stages for large supernodes and 1-3 constraints (ArmPL's dense kernels), deterministic")
