## fmesher's 3-D meshes (fm_mesh_3d), from given vertices and tetrahedra:
##   fm_mesh_3d:       the tetrahedra oriented and connected as fmesher's C++
##                     does (fmesher_mesh3d: tv, tt, tti, vv), the finite
##                     element matrices (fm_fem, R code), fm_sizes, point
##                     location and barycentric coordinates (fm_bary, C++
##                     TetraLocator) at random points and at the vertices,
##                     edges and faces, their tetrahedra and points
##                     (fm_bary_simplex, fm_bary_loc), the projector
##                     (fm_basis), fm_evaluate,
##                     fm_bbox, fm_diameter, fm_centroids, fm_components, and
##                     R-INLA's SPDE models on them (inla.spde2.pcmatern and
##                     inla.spde2.matern, d = 3);
##   spde_3d_gaussian: Gaussian data in a cube, a pcmatern field on its
##                     tetrahedral mesh, through a projector matrix.
## fmesher has no 3-D mesh generator of its own (fm_delaunay_3d is Qhull's,
## through the geometry package), so the meshes are Kuhn triangulations of
## cubes, with jittered interior vertices.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261202)

## Kuhn's triangulation of k^3 cubes of side h: six tetrahedra per cube
## around its main diagonal, one per order of the axes. Their orientations
## alternate, so fmesher reorients half of them.
kuhn <- function(k, h = 1 / k, origin = c(0, 0, 0)) {
    g <- as.matrix(expand.grid(x = 0:k, y = 0:k, z = 0:k))
    id <- function(c) 1L + c[1] + (k + 1L) * (c[2] + (k + 1L) * c[3])
    perms <- list(c(1, 2, 3), c(1, 3, 2), c(2, 1, 3), c(2, 3, 1), c(3, 1, 2), c(3, 2, 1))
    tv <- matrix(0L, 0, 4)
    for (l in 0:(k - 1)) for (j in 0:(k - 1)) for (i in 0:(k - 1)) for (p in perms) {
        cur <- c(i, j, l)
        v <- id(cur)
        for (a in p) {
            cur[a] <- cur[a] + 1L
            v <- c(v, id(cur))
        }
        tv <- rbind(tv, as.integer(v))
    }
    loc <- g * h
    loc <- loc + matrix(origin, nrow(loc), 3, byrow = TRUE)
    inner <- which(apply(g, 1, function(r) all(r > 0 & r < k)))
    list(loc = unname(loc), tv = unname(tv), inner = inner, h = h)
}

## The cube [0, 1]^3 in 3^3 Kuhn cells, its 8 interior vertices jittered.
cube <- kuhn(3)
cube$loc[cube$inner, ] <- cube$loc[cube$inner, ] + round(runif(3 * length(cube$inner), -0.08, 0.08) * cube$h, 4)
## Two unit cubes apart (two components).
a <- kuhn(1)
b <- kuhn(1, origin = c(2, 0, 0))
apart <- list(loc = rbind(a$loc, b$loc), tv = rbind(a$tv, b$tv + nrow(a$loc)))

meshes <- list(cube = fm_mesh_3d(cube$loc, cube$tv), apart = fm_mesh_3d(apart$loc, apart$tv))
stopifnot(abs(sum(fm_fem(meshes$cube)$ta) - 1) < 1e-12, abs(sum(fm_fem(meshes$apart)$ta) - 2) < 1e-12)

## Query points: random points in the mesh's bounding box, its vertices, the
## midpoints of its edges, the centroids of its faces, points just outside
## and far outside, and a missing one.
query_points <- function(m, n) {
    tv <- m$graph$tv
    faces <- unique(t(apply(rbind(tv[, -1], tv[, -2], tv[, -3], tv[, -4]), 1, sort)))
    edges <- unique(t(apply(rbind(tv[, c(1, 2)], tv[, c(1, 3)], tv[, c(1, 4)], tv[, c(2, 3)], tv[, c(2, 4)],
                                  tv[, c(3, 4)]), 1, sort)))
    box <- apply(m$loc, 2, range)
    random <- cbind(runif(n, box[1, 1], box[2, 1]), runif(n, box[1, 2], box[2, 2]), runif(n, box[1, 3], box[2, 3]))
    rbind(random,
          m$loc,
          (m$loc[edges[, 1], ] + m$loc[edges[, 2], ]) / 2,
          (m$loc[faces[, 1], ] + m$loc[faces[, 2], ] + m$loc[faces[, 3], ]) / 3,
          c(-1e-15, 0.5, 0.5), c(1 + 1e-15, 0.5, 0.5), c(0.5, -0.1, 0.5), c(5, 5, 5),
          c(NA, 0.5, 0.5))
}

golden_fem <- function(fem) {
    c(lapply(fem[c("c0", "cc", "g1", "g2")], golden_sparse), list(va = golden_vec(fem$va), ta = golden_vec(fem$ta)))
}
spde_object <- function(s) {
    list(B0 = golden_matrix(s$param.inla$B0), B1 = golden_matrix(s$param.inla$B1),
         B2 = golden_matrix(s$param.inla$B2), theta_mu = golden_vec(s$param.inla$theta.mu),
         M0 = golden_sparse(s$param.inla$M0), M1 = golden_sparse(s$param.inla$M1),
         M2 = golden_sparse(s$param.inla$M2),
         hyper = lapply(s$f$hyper.default, function(h) drop_null(list(
             prior = h$prior, param = golden_vec(h$param), initial = h$initial, fixed = h$fixed))))
}

mesh_output <- function(m, given, points) {
    bary <- fm_bary(m, points)
    field <- sin(3 * m$loc[, 1]) + m$loc[, 2]^2 - m$loc[, 3]
    comp <- fm_components(m)
    sizes <- fm_sizes(m)
    centroids <- fm_centroids(m, format = "df")
    list(given = list(loc = golden_matrix(given$loc), tv = golden_matrix(given$tv)),
         loc = golden_matrix(m$loc), tv = golden_matrix(m$graph$tv), tt = golden_matrix(m$graph$tt),
         tti = golden_matrix(m$graph$tti), vv = golden_sparse(m$graph$vv), n = m$n, manifold = m$manifold,
         manifold_dim = fm_manifold_dim(m), dof = fm_dof(m),
         fem = golden_fem(fm_fem(m)),
         sizes = list(cell = golden_vec(sizes$cell), cell_face = golden_matrix(sizes$cell_face),
                      cell_edge = golden_matrix(sizes$cell_edge), vertex = golden_vec(sizes$vertex)),
         points = golden_matrix(points),
         bary_index = golden_vec(bary$index), bary_where = golden_matrix(bary$where),
         bary_simplex = golden_matrix(fm_bary_simplex(m, bary)), bary_loc = golden_matrix(fm_bary_loc(m, bary)),
         A = golden_sparse(fm_basis(m, points)),
         field = golden_vec(field), evaluated = golden_vec(fm_evaluate(m, loc = points, field = field)),
         bbox = lapply(fm_bbox(m), golden_vec), diameter = fm_diameter(m),
         centroids = golden_matrix(as.matrix(centroids[, c("x", "y", "z")])),
         components = list(vertex = golden_vec(comp$vertex), tetra = golden_vec(comp$tetra),
                           info = golden_df(comp$info)),
         pcmatern = spde_object(inla.spde2.pcmatern(m, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))),
         matern = spde_object(inla.spde2.matern(m)))
}

write_golden("fm_mesh_3d",
             inputs = list(),
             output = list(cube = mesh_output(meshes$cube, cube, query_points(meshes$cube, 60)),
                           apart = mesh_output(meshes$apart, apart, query_points(meshes$apart, 30))),
             description = "fmesher's fm_mesh_3d: orientation, neighbours, fm_fem, fm_sizes, fm_bary, fm_bary_simplex, fm_bary_loc, fm_basis, utilities, spde2 objects")

## Gaussian data in the cube, a pcmatern field (alpha = 2, so nu = 1/2 in
## three dimensions), 5 prediction locations.
mesh <- meshes$cube
n <- 80
s <- matrix(round(runif(3 * (n + 5)), 4), ncol = 3)
f <- function(s) sin(3 * s[, 1]) + cos(2 * s[, 2]) * s[, 3]
y <- c(round(1 + f(s[seq_len(n), ]) + rnorm(n, sd = 0.2), 4), rep(NA, 5))
A <- fm_basis(mesh, s)
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
r <- golden_inla(y ~ 1 + f(field, model = spde), data = list(y = y, field = seq_len(mesh$n)),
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
write_golden("spde_3d_gaussian",
             inputs = list(points = golden_matrix(s), y = y, A = golden_sparse(A)),
             output = out,
             description = "Gaussian data in the unit cube, pcmatern field on a tetrahedral fm_mesh_3d")
