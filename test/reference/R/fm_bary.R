## fmesher's barycentric coordinates, manifolds and mesh assessment:
##   bary:     fm_bary, fm_bary_loc and fm_bary_simplex on a planar mesh
##             (fmexample's: points inside, outside, at vertices, on edges,
##             missing), sphere meshes (radius 1 and the Earth's, points off
##             the sphere), 1-D meshes (linear, nearest, restricted, cyclic),
##             a 2-D lattice (points inside, as fmesher fails for others), an
##             N-d lattice and a collection of 1-D meshes (by number and by
##             name; points of no space make fmesher fail);
##   manifold: fm_manifold (with types), fm_manifold_dim and
##             fm_manifold_type of meshes, lattices and a tensor space;
##   assess:   fm_assess of fmexample's mesh on a 40 × 30 lattice, and the
##             size of its default lattice.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})
set.seed(20261201)

bary_case <- function(b) list(index = golden_vec(b$index), where = golden_matrix(b$where))
mesh_case <- function(m) list(loc = golden_matrix(m$loc), tv = golden_matrix(m$graph$tv))

## Planar mesh.
mesh <- fmexample$mesh
tv <- mesh$graph$tv
planar_pts <- rbind(
    matrix(runif(40, -6, 6), 20, 2),
    mesh$loc[c(1, 5, 9), 1:2],
    (mesh$loc[tv[1:3, 1], 1:2] + mesh$loc[tv[1:3, 2], 1:2]) / 2,
    c(100, 100), c(NA, 0)
)
planar <- fm_bary(mesh, planar_pts)

## Sphere meshes, of radius 1 and the Earth's (km).
sphere <- fm_rcdt_2d_inla(globe = 3)
sphere_pts <- matrix(rnorm(3 * 15), 15, 3)
sphere_pts <- rbind(sphere_pts / sqrt(rowSums(sphere_pts^2)), 2 * sphere_pts[1:3, ] / sqrt(rowSums(sphere_pts[1:3, ]^2)),
                    sphere$loc[c(2, 7), ])
sph <- fm_bary(sphere, sphere_pts)
globe <- fm_rcdt_2d_inla(globe = 3, crs = fm_crs("globe"))
globe_pts <- 6371 * sphere_pts[1:15, ]
glb <- fm_bary(globe, globe_pts)

## 1-D meshes.
m1 <- fm_mesh_1d(c(0, 1, 3, 6, 10))
x1 <- c(-1, 0, 0.5, 2.9, 3, 9.99, 10, 11)
m1c <- fm_mesh_1d(c(0, 1, 3, 6), interval = c(0, 8), boundary = "cyclic")
x1c <- c(-1, 0, 0.5, 5, 7, 8, 9, 15.5)

## Lattices.
lat <- fm_lattice_2d(x = c(0, 1, 3), y = c(0, 2, 3, 5))
lat_pts <- cbind(c(0, 0.5, 1, 2.5, 3, 0.2), c(0, 1, 2, 4.5, 5, 3))
latN <- fm_lattice_Nd(list(c(0, 1, 3), c(0, 2), c(0, 1, 2)))
latN_pts <- rbind(c(0.5, 1, 0.5), c(2, 0.5, 1.5), c(3, 2, 2), c(0, 0, 0), c(4, 1, 1))

## A collection of 1-D meshes.
m2 <- fm_mesh_1d(c(0, 2, 4))
coll <- fm_collect(list(a = m1, b = m2))
coll_x <- c(0.5, 2, 7, 5, 3.5)
coll_index <- c(1, 2, 2, 1, 2)
coll_bary <- fm_bary(coll, list(loc = coll_x, index = coll_index))
coll_named <- fm_bary(coll, list(loc = c(0.5, 2), index = c("b", "a")))

## Manifolds.
tensor <- fm_tensor(list(space = mesh, time = m1))
manifold_of <- function(x) list(
    manifold = fm_manifold(x), dim = fm_manifold_dim(x), type = fm_manifold_type(x),
    is_S = fm_manifold(x, "S"), is_R2 = fm_manifold(x, "R2"), is_2 = fm_manifold(x, "2"),
    is_S1_or_R2 = fm_manifold(x, c("S1", "R2")))

## Mesh assessment.
assess <- fm_assess(mesh, spatial.range = 3, alpha = 2, dims = c(40, 30))
assess_xy <- sf::st_coordinates(assess)
assess_default <- fm_assess(mesh, spatial.range = 3, alpha = 2)

write_golden("fm_bary",
             inputs = list(mesh = mesh_case(mesh), planar_pts = golden_matrix(planar_pts),
                           sphere = mesh_case(sphere), sphere_pts = golden_matrix(sphere_pts),
                           globe = mesh_case(globe), globe_pts = golden_matrix(globe_pts),
                           x1 = golden_vec(x1), x1c = golden_vec(x1c),
                           lat_pts = golden_matrix(lat_pts), latN_pts = golden_matrix(latN_pts),
                           coll_x = golden_vec(coll_x), coll_index = golden_vec(coll_index)),
             output = list(
                 planar = bary_case(planar),
                 planar_loc = golden_matrix(fm_bary_loc(mesh, planar)),
                 planar_simplex = golden_matrix(fm_bary_simplex(mesh, planar)),
                 sphere = bary_case(sph),
                 sphere_loc = golden_matrix(fm_bary_loc(sphere, sph)),
                 globe = bary_case(glb),
                 globe_loc = golden_matrix(fm_bary_loc(globe, glb)),
                 m1_linear = bary_case(fm_bary(m1, x1)),
                 m1_nearest = bary_case(fm_bary(m1, x1, method = "nearest")),
                 m1_restricted = bary_case(fm_bary(m1, x1, restricted = TRUE)),
                 m1_loc = golden_vec(fm_bary_loc(m1, fm_bary(m1, x1))),
                 m1_simplex = golden_matrix(fm_bary_simplex(m1, fm_bary(m1, x1))),
                 m1_simplices = golden_matrix(fm_bary_simplex(m1)),
                 m1c_linear = bary_case(fm_bary(m1c, x1c)),
                 m1c_nearest = bary_case(fm_bary(m1c, x1c, method = "nearest")),
                 m1c_loc = golden_vec(fm_bary_loc(m1c, fm_bary(m1c, x1c))),
                 m1c_simplices = golden_matrix(fm_bary_simplex(m1c)),
                 lattice = bary_case(fm_bary(lat, lat_pts)),
                 lattice_loc = golden_matrix(fm_bary_loc(lat, fm_bary(lat, lat_pts))),
                 lattice_simplices = golden_matrix(fm_bary_simplex(lat)),
                 latticeN = bary_case(fm_bary(latN, latN_pts)),
                 latticeN_loc = golden_matrix(fm_bary_loc(latN, fm_bary(latN, latN_pts))),
                 latticeN_simplices = golden_matrix(fm_bary_simplex(latN)),
                 collect = c(bary_case(coll_bary), list(space = golden_vec(coll_bary$collect.index))),
                 collect_named = bary_case(coll_named),
                 manifold = list(mesh = manifold_of(mesh), sphere = manifold_of(sphere), m1 = manifold_of(m1),
                                 m1c = manifold_of(m1c), lattice = manifold_of(lat), latticeN = manifold_of(latN),
                                 tensor = manifold_of(tensor), collect = manifold_of(coll)),
                 assess = list(x = golden_vec(assess_xy[, 1]), y = golden_vec(assess_xy[, 2]),
                               sd = golden_vec(assess$sd), sd_dev = golden_vec(assess$sd.dev),
                               sd_bound = golden_vec(assess$sd.bound), edge_len = golden_vec(assess$edge.len)),
                 assess_default_n = nrow(assess_default),
                 assess_default_sd_sum = sum(assess_default$sd, na.rm = TRUE)),
             description = "fmesher's fm_bary, fm_bary_loc, fm_bary_simplex, fm_manifold* and fm_assess")
