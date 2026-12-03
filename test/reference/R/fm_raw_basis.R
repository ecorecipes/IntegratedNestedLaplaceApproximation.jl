## fmesher's raw bases and Matérn tools:
##   raw:      fm_raw_basis: spherical harmonics (rotation invariant or not,
##             orders 0-3) and spherical B-splines (uniform area and
##             latitude knots) on a unit globe; spherical B-splines on a
##             globe of radius 2 (evaluated at the unscaled z, a bug);
##             tensor B-splines on a planar mesh; B-splines on 1-D meshes;
##   matern:   fm_matern_precision with alpha 2 and 3 on a planar mesh, 2 on a
##             sphere, 1 and 2 on a 1-D (degree 2) mesh (alpha 1 in 2-D gives
##             nu = 0, and fmesher a matrix of NaN);
##   cov:      fm_covariance(Q, A1, A2) and its partial inverse.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261202)

globe <- fm_rcdt_2d_inla(globe = 2)
globe2 <- globe
globe2$loc <- globe$loc * 2
mesh <- fm_mesh_2d_inla(loc = matrix(runif(16), 8, 2), max.edge = c(0.35, 0.8), offset = c(0.1, 0.3))
mesh1 <- fm_mesh_1d(c(0, 0.5, 2, 3, 4.5, 6), degree = 2)

raw <- list(
    harm_inv = golden_matrix(fm_raw_basis(globe, type = "sph.harm", n = 3, rot.inv = TRUE)),
    harm = golden_matrix(fm_raw_basis(globe, type = "sph.harm", n = 3, rot.inv = FALSE)),
    harm0 = golden_matrix(fm_raw_basis(globe, type = "sph.harm", n = 0, rot.inv = FALSE)),
    spline_area = golden_matrix(fm_raw_basis(globe, type = "b.spline", n = 5, degree = 2)),
    spline_lat = golden_matrix(fm_raw_basis(globe, type = "b.spline", n = 4, degree = 3,
                                            knot.placement = "uniform.latitude")),
    spline_radius2 = golden_matrix(fm_raw_basis(globe2, type = "b.spline", n = 3, degree = 2)),
    spline_planar = golden_sparse(fm_raw_basis(mesh, type = "b.spline", n = c(3, 4), degree = 2)),
    spline_planar1 = golden_sparse(fm_raw_basis(mesh, type = "b.spline", n = 3, degree = 1,
                                                boundary = "neumann")),
    spline_1d = golden_sparse(fm_raw_basis(mesh1, type = "b.spline", n = 4, degree = 2)),
    spline_1d_free = golden_sparse(fm_raw_basis(mesh1, type = "b.spline", n = 3, degree = 2,
                                                boundary = "free", free.clamped = FALSE)))

matern <- list(
    planar2 = golden_sparse(fm_matern_precision(mesh, alpha = 2, rho = 0.4, sigma = 1.5)),
    planar3 = golden_sparse(fm_matern_precision(mesh, alpha = 3, rho = 0.4, sigma = 1.5)),
    sphere2 = golden_sparse(fm_matern_precision(globe, alpha = 2, rho = 0.7, sigma = 2)),
    line2 = golden_sparse(fm_matern_precision(mesh1, alpha = 2, rho = 2, sigma = 0.5)),
    line1 = golden_sparse(fm_matern_precision(mesh1, alpha = 1, rho = 2, sigma = 0.5)))

Q <- fm_matern_precision(mesh, alpha = 2, rho = 0.4, sigma = 1.5)
pts <- matrix(runif(10), 5, 2)
A1 <- fm_basis(mesh, pts)
A2 <- fm_basis(mesh, pts[1:3, ])
cov <- list(A1A2 = golden_matrix(as.matrix(fm_covariance(Q, A1, A2))),
            partial = golden_sparse(fm_covariance(Q, partial = TRUE)))

write_golden("fm_raw_basis",
             inputs = list(globe_loc = golden_matrix(globe$loc), globe_tv = golden_matrix(globe$graph$tv),
                           loc = golden_matrix(mesh$loc), tv = golden_matrix(mesh$graph$tv),
                           knots1 = golden_vec(mesh1$loc), pts = golden_matrix(pts)),
             output = list(raw = raw, matern = matern, cov = cov),
             description = "fm_raw_basis (harmonics, B-splines), fm_matern_precision, fm_covariance")
