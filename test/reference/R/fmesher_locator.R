## fmesher's point location and projector at mesh vertices and on edges
## (fmesher_bary, fm_basis): there the barycentric coordinates carry rounding
## residuals whose pattern depends on the triangle fmesher picks.
##   fmesher_locator_points:  a mesh through scattered points; queries at every
##                            vertex, on edges, inside and outside;
##   fmesher_locator_lattice: a mesh through a lattice; queries on the lattice
##                            and at half-integers (on edges).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261203)

locate <- function(mesh, q) {
    raw <- fmesher:::fmesher_bary(mesh$loc, mesh$graph$tv - 1L, cbind(q, 0), list())
    index <- as.vector(raw$index)
    index <- ifelse(index >= 0, index + 1L, NA)
    list(index = index, where = golden_matrix(raw$where), A = golden_sparse(fm_basis(mesh, q)))
}

boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
pts <- matrix(round(runif(2 * 30), 3), 30, 2)
mesh <- fm_mesh_2d_inla(loc = pts, loc.domain = boundary, max.edge = c(0.15, 0.4), offset = c(0.1, 0.3),
                        cutoff = 0)
tv <- mesh$graph$tv
mid <- (mesh$loc[tv[, 1], 1:2] + mesh$loc[tv[, 2], 1:2]) / 2
q <- rbind(mesh$loc[, 1:2], mid[seq(1, nrow(mid), by = 3), ], matrix(runif(2 * 20), 20, 2),
           c(5, 5), c(-3, 0.5))
write_golden("fmesher_locator_points",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(tv), points = golden_matrix(q)),
             output = locate(mesh, q),
             description = "fmesher_bary and fm_basis at the vertices, on edges, inside and outside a mesh")

grid <- as.matrix(expand.grid(0:4, 0:4))
mesh2 <- fm_mesh_2d_inla(loc = grid, max.edge = 2, cutoff = 0)
q2 <- rbind(as.matrix(expand.grid(seq(0, 4, by = 0.5), seq(0, 4, by = 0.5))), c(0.25, 0.75), c(2.5, 3.25))
write_golden("fmesher_locator_lattice",
             inputs = list(loc = golden_matrix(mesh2$loc[, 1:2]), tv = golden_matrix(mesh2$graph$tv),
                           points = golden_matrix(q2)),
             output = locate(mesh2, q2),
             description = "fmesher_bary and fm_basis on a lattice mesh at lattice points and half-integers")
