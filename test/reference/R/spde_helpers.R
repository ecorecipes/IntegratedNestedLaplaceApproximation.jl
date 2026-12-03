## R-INLA's SPDE helpers: inla.spde.make.block.A (every rescaling, with
## weights, an empty block and a zero row) and inla.spde2.matern.sd.basis
## (both methods, with and without local offset compensation) on a small
## mesh, whose non-stationary standard deviation and range vary with x.
## Deterministic, TAUCS.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
suppressPackageStartupMessages(library(fmesher))

csc <- function(M) {
    M <- as(as(M, "CsparseMatrix"), "generalMatrix")
    list(i = M@i + 1L, p = M@p, x = M@x, nrow = nrow(M), ncol = ncol(M))
}

set.seed(20261204)
A <- rsparsematrix(10, 6, density = 0.4, rand.x = function(n) round(runif(n, -1, 2), 3))
A[4, ] <- 0
A <- drop0(A)
block <- c(1, 1, 2, 2, 2, 3, 3, 1, 5, 5)
weights <- round(runif(10, 0.5, 2), 3)
blockA <- lapply(c("none", "count", "weights", "sum"), function(r)
    csc(INLA::inla.spde.make.block.A(A, block, n.block = 5, weights = weights, rescale = r)))
names(blockA) <- c("none", "count", "weights", "sum")
blockA$unweighted <- csc(INLA::inla.spde.make.block.A(A, block))

mesh <- fm_mesh_2d(loc.domain = matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE),
                   max.edge = c(0.25, 0.5), offset = c(0.1, 0.3), cutoff = 0.08)
x <- mesh$loc[, 1]
B.sd <- cbind(0, 1, x)
B.range <- cbind(log(0.3), 1, x)
basis <- function(method, local) {
    b <- INLA::inla.spde2.matern.sd.basis(mesh, B.sd = B.sd, B.range = B.range, method = method,
                                         local.offset.compensation = local)
    list(B_tau = golden_matrix(b$B.tau), B_kappa = golden_matrix(b$B.kappa))
}
write_golden("spde_helpers",
             inputs = list(A = csc(A), block = block, weights = weights,
                           loc = golden_matrix(mesh$loc), tv = golden_matrix(mesh$graph$tv),
                           B_sd = golden_matrix(B.sd), B_range = golden_matrix(B.range)),
             output = list(block_A = blockA, sd_basis_1 = basis(1, FALSE), sd_basis_1_local = basis(1, TRUE),
                           sd_basis_0 = basis(0, FALSE), sd_basis_0_local = basis(0, TRUE)),
             description = "R-INLA's inla.spde.make.block.A and inla.spde2.matern.sd.basis")
