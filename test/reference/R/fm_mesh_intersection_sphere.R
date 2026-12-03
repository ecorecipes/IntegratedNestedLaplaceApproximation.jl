## fmesher's fm_mesh_intersection on sphere meshes: the vertices, triangles
## and segments of the intersection mesh, for
##   triangle: a unit-sphere mesh (fm_rcdt_2d_inla(globe = 3)) and a
##             spherical triangle (boundary segments in 3-D coordinates);
##   finer:    the mesh subdivided (n = 1) and the same triangle;
##   hole:     the triangle clockwise, a hole: the rest of the sphere;
##   sf:       the mesh with the CRS "sphere" and an sf polygon with a hole
##             in longitude and latitude ("longlat_norm");
##   cap:      the mesh's triangles with centroids above z = 0.3 (fm_subset)
##             and a polygon partly outside them;
##   none:     the cap and a polygon outside it (NULL);
##   globe:    a mesh of the Earth's radius (CRS "globe") and the sf polygon,
##             where fmesher fails (its split points are on the unit sphere).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})

mesh_case <- function(m) {
    if (is.null(m)) return(NULL)
    list(loc = golden_matrix(m$loc), tv = golden_matrix(m$graph$tv),
         bnd = golden_matrix(m$segm$bnd$idx), bnd_grp = golden_vec(m$segm$bnd$grp),
         int = golden_matrix(m$segm$int$idx), int_grp = golden_vec(m$segm$int$grp),
         crs_null = fm_crs_is_null(fm_crs(m)))
}
segm_case <- function(s) list(loc = golden_matrix(s$loc), idx = golden_matrix(s$idx),
                              grp = if (is.null(s$grp)) NULL else golden_vec(s$grp))
xyz <- function(ll) cbind(cos(ll[, 2] * pi / 180) * cos(ll[, 1] * pi / 180),
                          cos(ll[, 2] * pi / 180) * sin(ll[, 1] * pi / 180),
                          sin(ll[, 2] * pi / 180))

mesh <- fm_rcdt_2d_inla(globe = 3)
sub <- fm_subdivide(mesh, 1)
ll <- rbind(c(-10, 0), c(30, 5), c(10, 40))
segm <- fm_segm(xyz(ll), is.bnd = TRUE)
segm_cw <- fm_segm(xyz(ll[3:1, ]), is.bnd = TRUE)

mesh_crs <- fm_rcdt_2d_inla(globe = 3, crs = fm_crs("sphere"))
outer <- rbind(c(-30, -10), c(40, -5), c(35, 50), c(-20, 45), c(-30, -10))
hole <- rbind(c(0, 10), c(10, 25), c(15, 10), c(0, 10))
poly <- sf::st_sfc(sf::st_polygon(list(outer, hole)), crs = sf::st_crs(fm_crs("longlat_norm")))

centroid_z <- (mesh$loc[mesh$graph$tv[, 1], 3] + mesh$loc[mesh$graph$tv[, 2], 3] +
               mesh$loc[mesh$graph$tv[, 3], 3]) / 3
cap <- fm_subset(mesh, which(centroid_z > 0.3))
ll_cap <- rbind(c(0, 10), c(60, 30), c(20, 80))
segm_cap <- fm_segm(xyz(ll_cap), is.bnd = TRUE)
ll_far <- rbind(c(0, -60), c(40, -50), c(20, -30))
segm_far <- fm_segm(xyz(ll_far), is.bnd = TRUE)

mesh_globe <- fm_rcdt_2d_inla(globe = 3, crs = fm_crs("globe"))
globe <- tryCatch(fm_mesh_intersection(mesh_globe, poly), error = function(e) conditionMessage(e))

write_golden("fm_mesh_intersection_sphere",
             inputs = list(mesh = mesh_case(mesh), sub = mesh_case(sub), cap = mesh_case(cap),
                           segm = segm_case(segm), segm_cw = segm_case(segm_cw),
                           segm_cap = segm_case(segm_cap), segm_far = segm_case(segm_far),
                           outer = golden_matrix(outer), hole = golden_matrix(hole)),
             output = list(
                 triangle = mesh_case(fm_mesh_intersection(mesh, segm)),
                 finer = mesh_case(fm_mesh_intersection(sub, segm)),
                 hole = mesh_case(fm_mesh_intersection(mesh, segm_cw)),
                 sf = mesh_case(fm_mesh_intersection(mesh_crs, poly)),
                 cap = mesh_case(fm_mesh_intersection(cap, segm_cap)),
                 none = is.null(fm_mesh_intersection(cap, segm_far)),
                 globe_error = is.character(globe)),
             description = "fmesher's fm_mesh_intersection of sphere meshes and polygons")
