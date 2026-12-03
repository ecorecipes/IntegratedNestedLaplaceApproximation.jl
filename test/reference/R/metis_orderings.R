## R-INLA's fill-reducing orderings under smtp = "taucs" (GMRFLib's
## compute_reordering_TAUCS -> taucs_ccs_metis5 -> METIS_NodeND, with R-INLA's
## options) for small and large graphs: paths and an RW2 band, random graphs,
## the poisson_iid_rw1 latent graph, Germany's 544 regions, a lattice, two
## SPDE meshes and an AR1 x SPDE Kronecker product. Graphs are written as
## 1-based upper-triangle edge lists; the Kronecker product is
## kron(path(time), spde_small), built by the reader. `remap[i]` is the new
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

set.seed(20261126)
germany <- inla.graph2matrix(inla.read.graph(system.file("demodata/germany.graph", package = "INLA")))
data(SPDEtoy)
loc <- cbind(SPDEtoy$s1, SPDEtoy$s2)
mesh <- fm_mesh_2d_inla(loc = loc, max.edge = c(0.1, 0.3), offset = c(0.05, 0.3), cutoff = 0.02)
mesh_small <- fm_mesh_2d_inla(loc = loc, max.edge = c(0.2, 0.4), cutoff = 0.05)
spde_precision <- function(m) inla.spde2.precision(inla.spde2.matern(m, alpha = 2), theta = c(0, 0))
pir <- jsonlite::fromJSON(file.path("test", "reference", "golden", "poisson_iid_rw1.json"),
                          simplifyVector = FALSE)$output$configs$config[[1]]$Q
pir <- sparseMatrix(i = unlist(pir$i), j = unlist(pir$j), x = 1, dims = c(unlist(pir$nrow), unlist(pir$ncol)))

graphs <- list(
    path20 = band(20, 1),
    rw2_50 = band(50, 2),
    random60 = random_graph(60, 80),
    random300 = random_graph(300, 500),
    random2000 = random_graph(2000, 4000),
    poisson_iid_rw1 = pir,
    germany = germany,
    lattice30 = lattice(30, 30),
    spde_small = spde_precision(mesh_small),
    spde = spde_precision(mesh)
)
graphs <- lapply(graphs, symmetric_pattern)
time <- 10
kron <- kronecker(band(time, 1), graphs$spde_small)

remap <- lapply(c(graphs, list(kron = kron)), function(Q) {
    r <- inla.qreordering(Q, reordering = "metis")
    stopifnot(r$name == "metis")
    r$reordering
})
write_golden("metis_orderings",
             inputs = list(graphs = lapply(graphs, function(Q) c(list(n = nrow(Q)), edges(Q))),
                           kron = list(time = time, space = "spde_small")),
             output = list(remap = remap),
             description = "R-INLA's METIS reorderings (smtp = taucs) of paths, random graphs, Germany, a lattice, SPDE meshes and a Kronecker product")
