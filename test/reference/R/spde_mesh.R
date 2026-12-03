## fmesher meshes, finite element matrices and projector matrices (M11), and
## the spde2 objects R-INLA builds from them. No inla() run: these are the
## inputs of the SPDE models, compared at classes T0/T1.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261130)

golden_fem <- function(fem) {
    lapply(fem[intersect(c("c0", "c1", "g1", "g2", "cc"), names(fem))], golden_sparse)
}

## A 2-D mesh of the unit square with an outer extension.
boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.3, 0.6), offset = c(0.15, 0.4))
fem <- fm_fem(mesh, order = 2)

## Points: random ones (some outside the mesh), and three mesh vertices.
pts <- rbind(matrix(round(runif(40, -0.8, 1.8), 3), ncol = 2),
             c(2.5, 0.5), c(-1, -1),
             mesh$loc[c(1, 7, 20), 1:2])
bary <- fm_bary(mesh, pts)
A <- fm_basis(mesh, pts)

pc <- INLA::inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
mat <- INLA::inla.spde2.matern(mesh)
spde_object <- function(s) {
    ## The M matrices are fm_fem's cc, g1 and g2 (checked here, not stored).
    stopifnot(identical(as.matrix(s$param.inla$M0), as.matrix(fem$cc)),
              identical(as.matrix(s$param.inla$M1), as.matrix(fem$g1)),
              identical(as.matrix(s$param.inla$M2), as.matrix(fem$g2)))
    list(B0 = golden_matrix(s$param.inla$B0), B1 = golden_matrix(s$param.inla$B1),
         B2 = golden_matrix(s$param.inla$B2),
         theta_mu = golden_vec(s$param.inla$theta.mu),
         theta_Q = golden_matrix(s$param.inla$theta.Q),
         hyper = lapply(s$f$hyper.default, function(h) drop_null(list(
             prior = h$prior, param = golden_vec(h$param), initial = h$initial,
             fixed = h$fixed))))
}

## 1-D meshes: degree 1 with each boundary condition.
loc1 <- c(0, 0.4, 1.1, 1.5, 2.6, 3)
pts1 <- c(-0.5, 0, 0.25, 0.4, 0.9, 1.5, 2.2, 3, 3.4)
mesh1 <- lapply(list(c("neumann", "neumann"), c("dirichlet", "free"),
                     c("free", "dirichlet"), c("cyclic", "cyclic")), function(b) {
    m <- if (b[1] == "cyclic") fm_mesh_1d(loc1, interval = c(0, 3.5), boundary = b)
         else fm_mesh_1d(loc1, boundary = b)
    list(boundary = b, interval = m$interval, loc = m$loc, m = m$m,
         fem = golden_fem(fm_fem(m, order = 2)),
         A = golden_sparse(fm_basis(m, pts1)))
})

write_golden("spde_mesh",
             inputs = list(boundary = golden_matrix(boundary), max_edge = c(0.3, 0.6),
                           offset = c(0.15, 0.4), points = golden_matrix(pts),
                           loc1 = loc1, points1 = pts1),
             output = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                           diameter = fm_diameter(mesh), fem = golden_fem(fem),
                           ta = golden_vec(fem$ta), va = golden_vec(fem$va),
                           bary_index = golden_vec(bary$index), bary_where = golden_matrix(bary$where),
                           A = golden_sparse(A),
                           pcmatern = spde_object(pc), matern = spde_object(mat),
                           mesh1d = mesh1),
             description = "fmesher 2-D and 1-D meshes, fm_fem, fm_basis and spde2 objects")
