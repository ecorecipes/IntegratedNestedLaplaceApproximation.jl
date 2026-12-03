## fmesher's integration on sphere meshes (fm_int on an S2 fm_mesh_2d):
##   unit:     a globe mesh of the unit sphere, the default "stable" method
##             (weights on the vertices) and "direct" (the subdivisions'
##             centroids, normalised to the sphere), nsub 9 and 2 (and
##             "direct" with nsub 9 on a coarser globe mesh);
##   globe:    the same mesh scaled to the Earth's radius (in km);
##   polygon:  a longitude-latitude polygon sampler (sf's s2 containment)
##             on the mesh with the "sphere" CRS, both methods;
##   samplers: a polar cap (a ring of longitudes, around the pole), a polygon
##             with a hole, a polygon on the mesh with the "globe" CRS, a
##             polygon in Mollweide coordinates (GEOS's planar containment),
##             one in longitude and latitude on the unit sphere itself,
##             and a longitude-latitude polygon on a planar mesh in UTM
##             coordinates (km);
##   points:   point samplers (unit weights).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})
set.seed(20261204)

ips_case <- function(ips) {
    xyz <- sf::st_coordinates(ips)
    list(loc = golden_matrix(xyz[, intersect(colnames(xyz), c("X", "Y", "Z")), drop = FALSE]),
         weight = golden_vec(ips$weight), block = golden_vec(ips$.block))
}

unit <- fm_rcdt_2d_inla(globe = 3, crs = fm_crs("sphere"))
small <- fm_rcdt_2d_inla(globe = 1)
globe <- fm_rcdt_2d_inla(globe = 3)
globe$loc <- unit$loc * 6370.997
cases <- list(
    unit_stable = ips_case(fm_int(unit)),
    unit_direct_nsub2 = ips_case(fm_int(unit, int.args = list(method = "direct", nsub = 2))),
    unit_stable_nsub2 = ips_case(fm_int(unit, int.args = list(nsub = 2))),
    small_direct = ips_case(fm_int(small, int.args = list(method = "direct"))),
    globe_stable = ips_case(fm_int(globe)),
    globe_direct_nsub2 = ips_case(fm_int(globe, int.args = list(method = "direct", nsub = 2))))

ring <- rbind(c(-10, 40), c(30, 40), c(30, 65), c(-10, 65), c(-10, 40))
polygon <- sf::st_sfc(sf::st_polygon(list(ring)), crs = sf::st_crs("EPSG:4326"))
polygons <- list(
    polygon_stable = tryCatch(ips_case(fm_int(unit, samplers = polygon)), error = function(e) conditionMessage(e)),
    polygon_direct = tryCatch(ips_case(fm_int(unit, samplers = polygon, int.args = list(method = "direct"))),
                              error = function(e) conditionMessage(e)))
longlat <- sf::st_crs("EPSG:4326")
ll_polygon <- function(...) sf::st_sfc(sf::st_polygon(list(...)), crs = longlat)
attempt <- function(expr) tryCatch(ips_case(expr), error = function(e) conditionMessage(e))
polar_ring <- rbind(cbind(seq(-180, 135, by = 45), 60), c(-180, 60))
outer <- rbind(c(-20, 30), c(40, 30), c(40, 70), c(-20, 70), c(-20, 30))
hole <- rbind(c(0, 40), c(20, 40), c(20, 60), c(0, 60), c(0, 40))
globe_crs <- globe
fm_crs(globe_crs) <- fm_crs("globe")
moll_ring <- rbind(c(-0.8, 0.3), c(0.6, 0.3), c(0.6, 0.9), c(-0.8, 0.9), c(-0.8, 0.3))
moll_polygon <- sf::st_sfc(sf::st_polygon(list(moll_ring)), crs = fm_crs("mollweide_norm"))
utm <- fm_crs("+proj=utm +zone=32 +datum=WGS84 +units=km")
utm_mesh <- fm_rcdt_2d_inla(as.matrix(expand.grid(seq(350, 600, by = 25), seq(5000, 5250, by = 25))), crs = utm)
utm_ring <- rbind(c(7.5, 45.5), c(9.5, 45.5), c(9.5, 47), c(7.5, 47), c(7.5, 45.5))
direct2 <- list(method = "direct", nsub = 2)
## The ring in longitude and latitude on the unit sphere itself.
norm_polygon <- sf::st_sfc(sf::st_polygon(list(ring)), crs = fm_crs("longlat_norm"))
samplers <- list(
    polar_stable = attempt(fm_int(unit, samplers = ll_polygon(polar_ring))),
    polar_direct = attempt(fm_int(unit, samplers = ll_polygon(polar_ring), int.args = direct2)),
    holes_stable = attempt(fm_int(unit, samplers = ll_polygon(outer, hole))),
    holes_direct = attempt(fm_int(unit, samplers = ll_polygon(outer, hole), int.args = direct2)),
    globe_polygon = attempt(fm_int(globe_crs, samplers = ll_polygon(ring))),
    mollweide_stable = attempt(fm_int(unit, samplers = moll_polygon)),
    mollweide_direct = attempt(fm_int(unit, samplers = moll_polygon, int.args = direct2)),
    norm_stable = attempt(fm_int(unit, samplers = norm_polygon)),
    norm_direct = attempt(fm_int(unit, samplers = norm_polygon, int.args = direct2)),
    utm_stable = attempt(fm_int(utm_mesh, samplers = ll_polygon(utm_ring))),
    utm_direct = attempt(fm_int(utm_mesh, samplers = ll_polygon(utm_ring), int.args = direct2)))
points <- sf::st_sfc(lapply(1:3, function(i) sf::st_point(unit$loc[i * 5, ])), crs = fm_crs("sphere"))
point_case <- tryCatch(ips_case(fm_int(unit, samplers = points)), error = function(e) conditionMessage(e))
ta <- fm_fem(unit, order = 1)$ta

write_golden("fm_int_sphere",
             inputs = list(loc = golden_matrix(unit$loc), tv = golden_matrix(unit$graph$tv),
                           small_loc = golden_matrix(small$loc), small_tv = golden_matrix(small$graph$tv),
                           ring = golden_matrix(ring), polar_ring = golden_matrix(polar_ring),
                           outer = golden_matrix(outer), hole = golden_matrix(hole),
                           moll_ring = golden_matrix(moll_ring), utm_loc = golden_matrix(utm_mesh$loc),
                           utm_tv = golden_matrix(utm_mesh$graph$tv), utm_ring = golden_matrix(utm_ring)),
             output = c(cases, polygons, samplers, list(points = point_case, ta = golden_vec(ta),
                                                          s2 = sf::sf_use_s2())),
             description = "fm_int on sphere meshes: whole mesh (stable, direct), a longlat polygon sampler, points")
