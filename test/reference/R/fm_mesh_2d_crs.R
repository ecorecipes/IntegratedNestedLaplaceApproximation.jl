## fm_mesh_2d_inla with a coordinate reference system: points (sf) and a
## boundary (fm_segm) in longitude and latitude, meshed in UTM zone 32 (km).
## fmesher transforms the sf points into `crs` once (fm_unify_coords), and the
## boundary segments in fm_mesh_2d_inla (unify_segm_coords) and again in each
## triangulation (fm_rcdt_2d_inla), as it does each triangulation's segments
## passed on to the next: from `crs` to itself. So max.edge, offset and cutoff
## are in the units of `crs` (km), and the mesh carries `crs`. Needs sf (PROJ).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})
set.seed(20261130)

golden_segm <- function(s) {
    list(given = TRUE, loc = golden_matrix(s$loc[, 1:2, drop = FALSE]), idx = golden_matrix(s$idx),
         grp = if (is.null(s$grp)) NULL else golden_vec(s$grp), is_bnd = all(fm_is_bnd(s)))
}
golden_mesh <- function(m) list(loc = golden_matrix(m$loc[, 1:2]), tv = golden_matrix(m$graph$tv), n = m$n,
                                idx_loc = golden_vec(m$idx$loc))
ll_spec <- "EPSG:4326"
utm_spec <- "+proj=utm +zone=32 +datum=WGS84 +units=km +no_defs"
ll <- fm_crs(ll_spec)
utm <- fm_crs(utm_spec)
lonlat <- cbind(runif(30, 7, 8.5), runif(30, 44.5, 45.8))
points <- sf::st_as_sf(data.frame(x = lonlat[, 1], y = lonlat[, 2]), coords = c("x", "y"), crs = ll)
boundary <- fm_segm(loc = cbind(c(6.8, 8.8, 8.8, 6.8), c(44.3, 44.3, 46, 46)), is.bnd = TRUE, crs = ll)
mesh <- fm_mesh_2d_inla(loc = points, boundary = boundary, max.edge = c(15, 50), cutoff = 2, crs = utm)
message("crs: ", mesh$n, " vertices, ", nrow(mesh$graph$tv), " triangles")

write_golden("fm_mesh_2d_crs",
             inputs = list(loc = golden_matrix(lonlat), loc_crs = ll_spec, boundary = golden_segm(boundary),
                           boundary_crs = ll_spec, crs = utm_spec, max_edge = c(15, 50), cutoff = 2),
             output = c(golden_mesh(mesh),
                        list(crs_wkt = fm_crs(mesh)$wkt,
                             loc_utm = golden_matrix(fm_transform(lonlat, crs = utm, crs0 = ll)),
                             boundary_utm = golden_matrix(fm_transform(boundary, crs = utm)$loc[, 1:2]))),
             description = "fm_mesh_2d_inla with crs: sf points and fm_segm boundary in EPSG:4326, mesh in UTM 32 (km)")
