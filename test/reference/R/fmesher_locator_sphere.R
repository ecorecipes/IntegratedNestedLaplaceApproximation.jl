## fmesher's point location on the sphere (fm_bary, fm_basis on an S2 mesh): at
## vertices the barycentric coordinates carry rounding residuals whose pattern
## depends on the triangle fmesher's locator picks, and on an edge they depend
## on the triangle (the areas of geodesic sub-triangles do not split an edge
## alike from both sides).
##   fmesher_locator_sphere: a globe mesh (fm_rcdt_2d_inla(globe = 3)) and a
##                           refined mesh around scattered points; queries at
##                           every vertex, at edge midpoints projected onto the
##                           sphere, and at random points. Also fm_bary's
##                           inputs to fmesher_bary (the mesh scaled to the unit
##                           sphere, the points normalised, with R's x^0.5) and
##                           its raw output.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261128)

locate <- function(mesh, q) {
    b <- fm_bary(mesh, q)
    unit_loc <- mesh$loc * (1 / mean(rowSums(mesh$loc^2)^0.5))
    unit_points <- q / rowSums(q^2)^0.5
    raw <- fmesher:::fmesher_bary(unit_loc, mesh$graph$tv - 1L, unit_points, list())
    list(index = golden_vec(b$index), where = golden_matrix(b$where), A = golden_sparse(fm_basis(mesh, q)),
         unit_loc = golden_matrix(unit_loc), unit_points = golden_matrix(unit_points),
         raw_index = golden_vec(as.vector(raw$index) + 1L), raw_where = golden_matrix(raw$where))
}
queries <- function(mesh, nrandom) {
    tv <- mesh$graph$tv
    mid <- (mesh$loc[tv[, 1], ] + mesh$loc[tv[, 2], ]) / 2
    mid <- mid[seq(1, nrow(mid), by = 3), ]
    u <- matrix(rnorm(3 * nrandom), nrandom, 3)
    rbind(mesh$loc, mid / rowSums(mid^2)^0.5, u / rowSums(u^2)^0.5)
}

globe <- fm_rcdt_2d_inla(globe = 3)
q <- queries(globe, 20)
u <- matrix(rnorm(3 * 30), 30, 3)
refined <- fm_rcdt_2d_inla(loc = u / rowSums(u^2)^0.5, globe = 2, refine = list(max.edge = 0.5),
                           crs = fm_crs("sphere"))
q2 <- queries(refined, 20)
write_golden("fmesher_locator_sphere",
             inputs = list(globe = list(loc = golden_matrix(globe$loc), tv = golden_matrix(globe$graph$tv),
                                        points = golden_matrix(q)),
                           refined = list(loc = golden_matrix(refined$loc), tv = golden_matrix(refined$graph$tv),
                                          points = golden_matrix(q2))),
             output = list(globe = locate(globe, q), refined = locate(refined, q2)),
             description = "fm_bary and fm_basis on S2 meshes at the vertices, on edges and at random points")
