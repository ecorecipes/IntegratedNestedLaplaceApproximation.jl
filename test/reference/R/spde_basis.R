## R-INLA's inla.spde.make.A with groups, replicates, weights and blocks
## (block, n.block and every block.rescale), and inla.spde.make.index: the
## projectors behind basis(mesh, points; group, replicate, ngroup, nrep,
## weights, block, n_block, block_rescale) and basis(mesh, name; ngroup,
## nrep), on a small planar mesh, with a point outside it (a zero
## row) and an empty block. Deterministic (no inla() call).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
suppressPackageStartupMessages(library(fmesher))

csc <- function(M) {
    M <- as(as(M, "CsparseMatrix"), "generalMatrix")
    list(i = M@i + 1L, p = M@p, x = M@x, nrow = nrow(M), ncol = ncol(M))
}

set.seed(20261202)
mesh <- fm_mesh_2d(loc.domain = matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE),
                   max.edge = c(0.3, 0.6), offset = c(0.1, 0.3), cutoff = 0.08)
n <- 12
loc <- matrix(round(runif(2 * n, 0, 1), 3), n, 2)
loc[7, ] <- c(5, 5)                                  # outside the mesh: a zero row
group <- rep(1:3, length.out = n)
repl <- rep(1:2, each = n / 2)
weights <- round(runif(n, 0.5, 2), 3)
block <- c(1, 1, 2, 2, 2, 3, 3, 1, 5, 5, 6, 6)       # block 4 empty
make <- function(...) csc(INLA::inla.spde.make.A(mesh, loc, ...))
blocks <- lapply(c("none", "count", "weights", "sum"), function(r)
    make(group = group, repl = repl, n.group = 3, n.repl = 2, weights = weights, block = block, n.block = 6,
         block.rescale = r))
names(blocks) <- c("none", "count", "weights", "sum")
output <- list(
    plain = make(),
    grouped = make(group = group, repl = repl, weights = weights),
    sized = make(group = group, repl = repl, n.group = 4, n.repl = 3, weights = 2),
    blocks = blocks,
    unweighted_block = make(block = block),
    nodes = csc(INLA::inla.spde.make.A(mesh, group = 2, n.group = 3)),
    index = INLA::inla.spde.make.index("field", n.spde = mesh$n, n.group = 3, n.repl = 2))
write_golden("spde_basis",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                           points = golden_matrix(loc), group = group, repl = repl, weights = weights,
                           block = block),
             output = output,
             description = "R-INLA's inla.spde.make.A (groups, replicates, weights, blocks) and inla.spde.make.index")
