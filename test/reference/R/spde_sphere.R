## Spherical meshes (M19): fmesher meshes on S², their finite element and
## projector matrices, and an SPDE model on the sphere.
##   spde_sphere_mesh:     fmesher_globe_points for 1..5 subsegments; the
##                         globe mesh fm_rcdt_2d_inla(globe = 4) and a refined
##                         mesh around data locations (fm_rcdt_2d_inla with
##                         crs = fm_crs("sphere")): loc, tv, fm_fem, fm_bary,
##                         fm_basis, fm_diameter and the spde2 objects;
##   spde_sphere_gaussian: Gaussian data on the sphere, pcmatern field on the
##                         globe mesh, through a projector matrix.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261127)

golden_fem <- function(fem) {
    c(lapply(fem[intersect(c("c0", "c1", "g1", "g2", "cc"), names(fem))], golden_sparse),
      list(ta = golden_vec(fem$ta), va = golden_vec(fem$va)))
}
spde_object <- function(s) {
    list(B0 = golden_matrix(s$param.inla$B0), B1 = golden_matrix(s$param.inla$B1),
         B2 = golden_matrix(s$param.inla$B2), theta_mu = golden_vec(s$param.inla$theta.mu),
         M0 = golden_sparse(s$param.inla$M0), M1 = golden_sparse(s$param.inla$M1),
         M2 = golden_sparse(s$param.inla$M2),
         hyper = lapply(s$f$hyper.default, function(h) drop_null(list(
             prior = h$prior, param = golden_vec(h$param), initial = h$initial, fixed = h$fixed))))
}
lonlat <- function(ll) {
    lon <- ll[, 1] * pi / 180
    lat <- ll[, 2] * pi / 180
    cbind(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat))
}

## Data locations on the unit sphere (from longitudes and latitudes in degrees).
n <- 60
ll <- cbind(round(runif(n, -180, 180), 2), round(runif(n, -70, 70), 2))
ll.pred <- cbind(round(runif(5, -180, 180), 2), round(runif(5, -70, 70), 2))
xyz <- lonlat(ll)
xyz.pred <- lonlat(ll.pred)

mesh_output <- function(mesh, points) {
    fem <- fm_fem(mesh, order = 2)
    bary <- fm_bary(mesh, points)
    list(loc = golden_matrix(mesh$loc), tv = golden_matrix(mesh$graph$tv), manifold = mesh$manifold,
         diameter = fm_diameter(mesh), fem = golden_fem(fem),
         bary_index = golden_vec(bary$index), bary_where = golden_matrix(bary$where),
         A = golden_sparse(fm_basis(mesh, points)),
         pcmatern = spde_object(inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))),
         matern = spde_object(inla.spde2.matern(mesh)))
}

globe <- fm_rcdt_2d_inla(globe = 4)
refined <- fm_rcdt_2d_inla(loc = xyz, globe = 2, refine = list(max.edge = 0.6), crs = fm_crs("sphere"))
points <- rbind(xyz, xyz.pred, globe$loc[c(1, 10, 40), ])
write_golden("spde_sphere_mesh",
             inputs = list(lonlat = golden_matrix(ll), lonlat_pred = golden_matrix(ll.pred),
                           points = golden_matrix(points)),
             output = list(globe_points = lapply(1:5, function(k)
                               golden_matrix(fmesher:::fmesher_globe_points(globe = k))),
                           globe = mesh_output(globe, points), refined = mesh_output(refined, points)),
             description = "fmesher meshes on the sphere: globe points, fm_fem, fm_bary, fm_basis, spde2 objects")

## Gaussian data on the sphere, pcmatern field, 5 prediction locations.
field <- function(s) sin(2 * atan2(s[, 2], s[, 1])) * cos(asin(s[, 3])) + s[, 3]
s <- rbind(xyz, xyz.pred)
y <- c(round(1 + field(xyz) + rnorm(n, sd = 0.2), 4), rep(NA, nrow(xyz.pred)))
A <- fm_basis(globe, s)
spde <- inla.spde2.pcmatern(globe, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
r <- golden_inla(y ~ 1 + f(field, model = spde), data = list(y = y, field = seq_len(globe$n)),
                 family = "gaussian", control.predictor = list(A = A, compute = TRUE))
out <- golden_extract(r)
out$marginals_random <- NULL
out$configs$config <- lapply(seq_along(out$configs$config), function(k) {
    c <- out$configs$config[[k]]
    c$Predictor <- NULL
    c$APredictor <- NULL
    c$Qinv <- NULL
    if (k > 2) c$Q <- c$Qprior <- c$ll_info <- NULL
    c
})
write_golden("spde_sphere_gaussian",
             inputs = list(points = golden_matrix(s), y = y, A = golden_sparse(A)),
             output = out,
             description = "Gaussian data on the sphere, pcmatern field on fm_rcdt_2d_inla(globe = 4)")
