## fmesher's finite element and basis extras:
##   fem2:    fm_fem(order = 3, aniso) on a planar mesh: c0, c1, b1, g1-g3,
##            k1-k3, va, ta, g1aniso-g3aniso;
##   fem_s2:  the same (order 3) on a sphere mesh;
##   aniso2:  a planar anisotropy given by two-column vectors;
##   deriv2, deriv_s2: fm_basis(derivatives = TRUE) on both meshes (A, dx,
##            dy, dz), with weights, a point outside and a missing point;
##   mesh1d:  1-D meshes of degree 0 (Neumann, Dirichlet/free, cyclic) with
##            fm_fem(order = 3), fm_basis, and fm_basis(derivatives = TRUE)
##            (an error for meshes that are not cyclic, but at inner points);
##            degree 1 and 2 meshes with fm_fem(order = 4).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261201)

golden_fem <- function(fem) {
    lapply(fem, function(m) if (inherits(m, "Matrix")) golden_sparse(m) else golden_vec(m))
}
golden_basis <- function(b) {
    out <- lapply(b[intersect(c("A", "dA", "d2A", "dx", "dy", "dz"), names(b))], golden_sparse)
    out$ok <- golden_vec(b$ok)
    out
}

mesh <- fm_mesh_2d_inla(loc = matrix(runif(24), 12, 2), max.edge = c(0.3, 0.7), offset = c(0.1, 0.3))
gamma <- 1 + mesh$loc[, 1]
vec <- cbind(cos(3 * mesh$loc[, 2]), sin(3 * mesh$loc[, 2]), 0)
fem2 <- fm_fem(mesh, order = 3, aniso = list(gamma, vec))
aniso2 <- fm_fem(mesh, order = 2, aniso = list(gamma, vec[, 1:2]))

globe <- fm_rcdt_2d_inla(globe = 2)
s_gamma <- 0.5 + globe$loc[, 3]^2
north <- cbind(-globe$loc[, 1] * globe$loc[, 3], -globe$loc[, 2] * globe$loc[, 3], 1 - globe$loc[, 3]^2)
fem_s2 <- fm_fem(globe, order = 3, aniso = list(s_gamma, north))

pts <- rbind(matrix(runif(30, -0.1, 1.1), 15, 2), c(5, 5), c(NA, 0.5))
w <- seq(0.5, 2, length.out = nrow(pts))
deriv2 <- fm_basis(mesh, loc = pts, weights = w, derivatives = TRUE)
s_pts <- matrix(rnorm(36), 12, 3)
s_pts <- s_pts / sqrt(rowSums(s_pts^2))
deriv_s2 <- fm_basis(globe, loc = s_pts, derivatives = TRUE)

knots <- c(0, 1, 2.5, 3, 4.5)
x <- c(-0.5, 0, 0.4, 0.5, 0.75, 1.75, 2.5, 2.8, 3.75, 4.5, 5.2, NA)
mesh1d <- list(
    neumann = fm_mesh_1d(knots, degree = 0),
    dirichlet_free = fm_mesh_1d(knots, degree = 0, boundary = c("dirichlet", "free")),
    cyclic = fm_mesh_1d(knots, degree = 0, interval = c(0, 5), boundary = "cyclic"))
## fmesher's degree-0 derivatives fail for a point nearest an end knot of a
## mesh that is not cyclic (its `dist` is not subset like the rest), so these
## are also taken at inner points only.
x_inner <- c(0.75, 1.75, 2.5, 2.8)
attempt <- function(expr) tryCatch(golden_basis(expr), error = function(e) conditionMessage(e))
cases1d <- lapply(mesh1d, function(m) list(fem = golden_fem(fm_fem(m, order = 3)),
                                          basis = golden_basis(fm_basis(m, x, full = TRUE)),
                                          deriv = attempt(fm_basis(m, x, derivatives = TRUE)),
                                          deriv_inner = attempt(fm_basis(m, x_inner, derivatives = TRUE))))
order4 <- list(degree1 = golden_fem(fm_fem(fm_mesh_1d(knots), order = 4)),
               degree2 = golden_fem(fm_fem(fm_mesh_1d(knots, degree = 2), order = 4)),
               free = golden_fem(fm_fem(fm_mesh_1d(knots, boundary = c("free", "dirichlet")), order = 4)))

write_golden("fm_fem_extras",
             inputs = list(loc = golden_matrix(mesh$loc), tv = golden_matrix(mesh$graph$tv),
                           gamma = golden_vec(gamma), vec = golden_matrix(vec),
                           globe_loc = golden_matrix(globe$loc), globe_tv = golden_matrix(globe$graph$tv),
                           s_gamma = golden_vec(s_gamma), north = golden_matrix(north),
                           pts = golden_matrix(pts), w = golden_vec(w), s_pts = golden_matrix(s_pts),
                           knots = golden_vec(knots), x = golden_vec(x), x_inner = golden_vec(x_inner)),
             output = list(fem2 = golden_fem(fem2), aniso2 = golden_fem(aniso2), fem_s2 = golden_fem(fem_s2),
                           deriv2 = golden_basis(deriv2), deriv_s2 = golden_basis(deriv_s2),
                           mesh1d = cases1d, order4 = order4),
             description = "fm_fem extras (order > 2, b1, k, va, ta, aniso), 2-D basis derivatives, 1-D degree 0")
