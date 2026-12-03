## fmesher's fm_mesh_intersection with the fixes of the fork ecorecipes/fmesher
## (upstream reports fmesher/032 to 038): a planar mesh and a quadrilateral at
## the unit scale, scaled by 1e3 and 1e6, and shifted to UTM-like coordinates
## (official fmesher never finishes beyond the unit scale: fmesher/038), and a
## triangle on fmesher's globe mesh on spheres of radius 1, 2 and 6370.997
## (official fmesher fails off the unit sphere: fmesher/034).
##
## Needs fmesher's fixed build: golden_io.R's FMESHER_REFERENCE = "fixes",
## the default. The golden records the build (FMESHER_BUILD, by default
## golden_io.R's record of it).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
if (golden_fmesher == "official") stop("official fmesher does not finish these intersections: use FMESHER_REFERENCE=fixes")
build <- Sys.getenv("FMESHER_BUILD", golden_fmesher_build)

mesh_case <- function(m) {
    if (is.null(m)) return(NULL)
    list(loc = golden_matrix(m$loc), tv = golden_matrix(m$graph$tv),
         bnd = golden_matrix(m$segm$bnd$idx), bnd_grp = golden_vec(m$segm$bnd$grp))
}

## The planar mesh, the quadrilateral (area 41.58), and their intersection at
## each scale and shift.
base <- fm_rcdt_2d_inla(
    loc = cbind(c(0, 10, 10, 0, 3, 7, 4), c(0, 0, 10, 10, 2, 6, 8)),
    refine = list(max.edge = 3)
)
poly <- rbind(c(1.3, 1.1), c(8.7, 2.2), c(7.9, 8.6), c(2.1, 7.3))
planar <- list(list(scale = 1, shift = c(0, 0)), list(scale = 1e3, shift = c(0, 0)),
               list(scale = 1e6, shift = c(0, 0)), list(scale = 1e3, shift = c(5e5, 6e6)))
planar_out <- lapply(planar, function(p) {
    mesh <- base
    mesh$loc[, 1:2] <- p$scale * mesh$loc[, 1:2] + matrix(p$shift, nrow(mesh$loc), 2, byrow = TRUE)
    segm <- fm_segm(p$scale * poly + matrix(p$shift, nrow(poly), 2, byrow = TRUE), is.bnd = TRUE)
    list(scale = p$scale, shift = p$shift, mesh_loc = golden_matrix(mesh$loc), polygon = golden_matrix(segm$loc),
         intersection = mesh_case(fm_mesh_intersection(mesh, segm)))
})

## A triangle on the globe mesh, on spheres of radius 1, 2 and 6370.997.
lonlat <- function(lon, lat, R = 1) {
    R * cbind(cos(lat * pi / 180) * cos(lon * pi / 180), cos(lat * pi / 180) * sin(lon * pi / 180), sin(lat * pi / 180))
}
globe <- fm_rcdt_2d_inla(globe = 3)
sphere_out <- lapply(c(1, 2, 6370.997), function(R) {
    mesh <- globe
    mesh$loc <- R * globe$loc
    segm <- fm_segm(lonlat(c(-10, 30, 10), c(0, 5, 40), R), is.bnd = TRUE)
    list(radius = R, mesh_loc = golden_matrix(mesh$loc), polygon = golden_matrix(segm$loc),
         intersection = mesh_case(fm_mesh_intersection(mesh, segm)))
})

write_golden("fm_mesh_intersection_fixes",
             inputs = list(fmesher_build = build, base_tv = golden_matrix(base$graph$tv),
                           globe_tv = golden_matrix(globe$graph$tv)),
             output = list(planar = planar_out, sphere = sphere_out),
             description = "fm_mesh_intersection with the fmesher fork's fixes (032-038): planar scales and spheres of other radii")
