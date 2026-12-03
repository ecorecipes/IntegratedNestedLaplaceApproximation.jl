## fmesher's fm_mesh_intersection (planar meshes): the vertices, triangles
## and segments of the intersection mesh, for
##   triangle: fmexample's mesh and a triangle (fmesher's first example);
##   two:      fmexample's mesh subdivided (n = 2) and two triangles;
##   hole:     the subdivided mesh within the mesh's inner boundary, then
##             within two triangles and around a third (a hole);
##   sf:       a mesh of random points and an sf polygon with a hole, partly
##             outside the mesh;
##   none:     a polygon outside the mesh (NULL);
## with the subdivided mesh (fm_subdivide, delaunay = TRUE) as well.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})
set.seed(20261204)

mesh <- fmexample$mesh
mesh_case <- function(m) {
    if (is.null(m)) return(NULL)
    list(loc = golden_matrix(m$loc), tv = golden_matrix(m$graph$tv),
         bnd = golden_matrix(m$segm$bnd$idx), bnd_grp = golden_vec(m$segm$bnd$grp),
         int = golden_matrix(m$segm$int$idx), int_grp = golden_vec(m$segm$int$grp))
}
segm_case <- function(s) list(loc = golden_matrix(s$loc), idx = golden_matrix(s$idx),
                              grp = if (is.null(s$grp)) NULL else golden_vec(s$grp))

segm <- fm_segm(rbind(c(-4, -4), c(4, -3), c(0, 4)), is.bnd = TRUE)
segm2 <- fm_segm(c(segm, fm_segm(rbind(c(-4, 0), c(-3, 0), c(-2, 2)), is.bnd = TRUE)))
inner_bnd <- fm_segm(mesh, boundary = FALSE)
fm_is_bnd(inner_bnd) <- TRUE
segm3 <- fm_segm(c(segm2, fm_segm(rbind(c(-1.5, 0), c(1, -0.5), c(0, -1.5)), is.bnd = TRUE)))
sub <- fm_subdivide(mesh, 2)
inner <- fm_mesh_intersection(sub, inner_bnd)

points <- matrix(runif(40), 20, 2)
mesh_sf <- fm_mesh_2d_inla(loc = points, max.edge = c(0.15, 0.4), offset = c(0.05, 0.2))
outer <- rbind(c(0.2, -0.3), c(1.2, 0.1), c(0.9, 0.8), c(0.3, 0.9), c(0.2, -0.3))
hole <- rbind(c(0.4, 0.3), c(0.7, 0.3), c(0.6, 0.6), c(0.4, 0.3))
poly_sf <- sf::st_sfc(sf::st_polygon(list(outer, hole)))
far <- fm_segm(rbind(c(20, 20), c(21, 20), c(20, 21)), is.bnd = TRUE)

write_golden("fm_mesh_intersection",
             inputs = list(mesh = mesh_case(mesh), mesh_sf = mesh_case(mesh_sf),
                           segm = segm_case(segm), segm2 = segm_case(segm2), segm3 = segm_case(segm3),
                           inner_bnd = segm_case(inner_bnd), far = segm_case(far),
                           outer = golden_matrix(outer), hole = golden_matrix(hole)),
             output = list(
                 triangle = mesh_case(fm_mesh_intersection(mesh, segm)),
                 two = mesh_case(fm_mesh_intersection(sub, segm2)),
                 inner = mesh_case(inner),
                 hole = mesh_case(fm_mesh_intersection(inner, segm3)),
                 sf = mesh_case(fm_mesh_intersection(mesh_sf, poly_sf)),
                 none = is.null(fm_mesh_intersection(mesh, far)),
                 subdivide_delaunay = mesh_case(fm_subdivide(mesh, 2, delaunay = TRUE))),
             description = "fmesher's fm_mesh_intersection of planar meshes and polygons; fm_subdivide(delaunay = TRUE)")
