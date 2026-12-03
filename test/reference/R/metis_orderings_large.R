## R-INLA's fill-reducing orderings under smtp = "taucs", as in
## metis_orderings.R, for graphs that take METIS's other paths: more than
## 5000 nodes (multilevel bisection of a coarsened graph), nodes of high
## degree (pruned, PFACTOR 200), nodes with identical neighbourhoods
## (compression, with equal and unequal weights), several components and
## isolated nodes, a large SPDE mesh, and AR1 x SPDE with 20 times. Graphs
## are written as 1-based upper-triangle edge lists; the Kronecker product is
## kron(path(time), spde_space), built by the reader. `remap[i]` is the new
## index of node i (GMRFLib's remap, as returned by inla.qreordering).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({library(Matrix); library(fmesher)})

edges <- function(Q) {
    T <- as(as(Q, "generalMatrix"), "TsparseMatrix")
    keep <- T@i < T@j & T@x != 0
    o <- order(T@j[keep], T@i[keep])
    list(i = T@i[keep][o] + 1L, j = T@j[keep][o] + 1L)
}
symmetric_pattern <- function(Q) {
    Q <- as(as(Q, "generalMatrix"), "TsparseMatrix")
    P <- sparseMatrix(i = c(Q@i, Q@j) + 1L, j = c(Q@j, Q@i) + 1L, x = 1, dims = dim(Q))
    P@x[] <- 1
    diag(P) <- 1
    P
}
band <- function(n, k) {
    P <- Matrix(0, n, n, sparse = TRUE)
    for (d in 0:k) P[abs(row(P) - col(P)) == d] <- 1
    P
}
lattice <- function(nr, nc) {
    id <- matrix(seq_len(nr * nc), nr, nc)
    e <- rbind(cbind(as.vector(id[-nr, ]), as.vector(id[-1, ])), cbind(as.vector(id[, -nc]), as.vector(id[, -1])))
    sparseMatrix(i = e[, 1], j = e[, 2], x = 1, dims = c(nr * nc, nr * nc), symmetric = TRUE)
}
random_graph <- function(n, m) {
    e <- unique(t(apply(matrix(sample.int(n, 2 * m, replace = TRUE), m, 2), 1, sort)))
    e <- e[e[, 1] != e[, 2], , drop = FALSE]
    sparseMatrix(i = e[, 1], j = e[, 2], x = 1, dims = c(n, n), symmetric = TRUE)
}
## Node k of the result is a copy of node base[k] of Q: copies of a node have
## identical neighbourhoods.
blow_up <- function(Q, base) {
    S <- sparseMatrix(i = seq_along(base), j = base, x = 1, dims = c(length(base), nrow(Q)))
    S %*% symmetric_pattern(Q) %*% t(S)
}
## Q with `nhub` extra nodes, each joined to a random fraction of Q's nodes.
with_hubs <- function(Q, nhub, fraction) {
    n <- nrow(Q)
    hub <- lapply(seq_len(nhub), function(h) sample.int(n, round(fraction * n)))
    i <- unlist(hub)
    j <- n + rep(seq_len(nhub), lengths(hub))
    H <- sparseMatrix(i = i, j = j, x = 1, dims = c(n + nhub, n + nhub), symmetric = TRUE)
    H[seq_len(n), seq_len(n)] <- Q
    H
}

set.seed(20261128)
data(SPDEtoy)
loc <- cbind(SPDEtoy$s1, SPDEtoy$s2)
spde_precision <- function(m) inla.spde2.precision(inla.spde2.matern(m, alpha = 2), theta = c(0, 0))
mesh_large <- fm_mesh_2d_inla(loc = loc, max.edge = c(0.035, 0.3), offset = c(0.02, 0.2), cutoff = 0.005)
mesh_space <- fm_mesh_2d_inla(loc = loc, max.edge = c(0.12, 0.4), cutoff = 0.03)
graphs <- list(
    lattice75 = lattice(75, 75),
    random8000 = random_graph(8000, 12000),
    spde_large = spde_precision(mesh_large),
    hubs = with_hubs(lattice(25, 25), 3, 0.4),
    twins = blow_up(lattice(20, 20), rep(seq_len(400), each = 3)),
    twins_partial = blow_up(lattice(30, 30), sort(c(seq_len(900), seq(3, 900, by = 3)))),
    disconnected = bdiag(lattice(20, 20), band(300, 2), Diagonal(10)),
    spde_space = spde_precision(mesh_space)
)
graphs <- lapply(graphs, symmetric_pattern)
time <- 20
kron <- kronecker(band(time, 1), graphs$spde_space)

remap <- lapply(c(graphs, list(kron = kron)), function(Q) {
    r <- inla.qreordering(Q, reordering = "metis")
    stopifnot(r$name == "metis")
    r$reordering
})
write_golden("metis_orderings_large",
             inputs = list(graphs = lapply(graphs, function(Q) c(list(n = nrow(Q)), edges(Q))),
                           kron = list(time = time, space = "spde_space")),
             output = list(remap = remap),
             description = "R-INLA's METIS reorderings (smtp = taucs) of graphs that take METIS's multilevel, pruning and compression paths")
