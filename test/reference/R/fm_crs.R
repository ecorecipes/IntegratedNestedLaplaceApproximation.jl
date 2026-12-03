## fmesher's coordinate reference systems (R/crs.R), with sf 1.1.0 on PROJ 9.5.1:
##   wkt:       the WKT tools on fmesher's predefined WKT texts and on sf's
##              (and fm_crs's) texts for EPSG codes and PROJ strings: the tree
##              both ways, fm_wkt_is_geocent, fm_wkt_projection_type, the
##              ellipsoid radius and length units, read and set;
##   crs:       fm_crs's input and WKT for strings (its round trip through
##              the PROJ string), and fm_crs_bounds;
##   transform: fm_transform between the predefined CRSs (the unit sphere,
##              the globe, longlat, mollweide, lambert and hammer maps), with
##              oblique rotations, longitudes wrapped and points outside the
##              bounds; between EPSG CRSs (UTM; the British National Grid,
##              where fmesher drops the datum shift: sf_project's result is
##              kept for comparison); of sf polygons (st_transform's
##              direct transformation); of a sphere mesh, a planar mesh,
##              segments and a lattice; fm_evaluator from a mollweide lattice
##              onto a sphere mesh; fm_detect_manifold.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})
set.seed(20261201)

predef <- fm_wkt_predef()
specs <- c("EPSG:4326", "EPSG:27700", "EPSG:32630", "EPSG:3857", "EPSG:4978", "EPSG:2056", "ESRI:54009",
           "+proj=utm +zone=33 +datum=WGS84 +units=km +no_defs")

## The WKT tools on predefined, sf and fm_crs texts.
texts <- c(predef,
           setNames(lapply(specs, function(s) sf::st_crs(s)$wkt), paste0("sf:", specs)),
           setNames(lapply(specs, function(s) fm_crs(s)$wkt), paste0("fm:", specs)))
wkt_case <- function(w) {
    tree <- fm_wkt_as_wkt_tree(w)
    radius <- tryCatch(fm_wkt_get_ellipsoid_radius(w), error = function(e) NA_real_)
    set_radius <- function(r) if (is.na(radius)) "" else fm_wkt_set_ellipsoid_radius(w, r)
    list(text = w, flat = fm_wkt_tree_as_wkt(tree), pretty = fm_wkt_tree_as_wkt(tree, pretty = TRUE),
         geocent = fm_wkt_is_geocent(w), type = if (is.null(t <- fm_wkt_projection_type(w))) "" else t,
         radius = radius, units = unique(names(fm_wkt_get_lengthunit(w))),
         radius_6371 = set_radius(6371), radius_third = set_radius(1 / 3), radius_1e5 = set_radius(1e5),
         km = suppressWarnings(fm_wkt_set_lengthunit(w, "km")), m = suppressWarnings(fm_wkt_set_lengthunit(w, "m")))
}
wkt <- lapply(texts, wkt_case)

## fm_crs for strings, and the bounds of CRSs.
crs <- lapply(c(names(predef), specs), function(s) {
    x <- fm_crs(s)
    list(spec = s, input = x$input, wkt = x$wkt, sf_wkt = sf::st_crs(if (s %in% names(predef)) predef[[s]] else s)$wkt)
})
bounds_case <- function(x) {
    b <- fm_crs_bounds(x)
    list(type = b$type, xlim = golden_vec(b$xlim), ylim = golden_vec(b$ylim), axis = golden_vec(b$axis),
         center = golden_vec(b$center), polygon = golden_matrix(b$polygon))
}
bounds <- lapply(setNames(nm = c(names(predef), "EPSG:4326", "EPSG:32630")), function(s) bounds_case(fm_crs(s)))

## Transformations. A case: the points, the CRSs (spec and oblique) and
## fm_transform's result; R's crs objects are fm_crs's unless `sf`.
lonlat <- rbind(cbind(runif(25, -180, 180), runif(25, -90, 90)),
                cbind(c(0, 90, -90, 180, -180, 45, 190, -200, 10, 0), c(0, 0, 90, -90, 45, 60, 10, -5, 95, -90)))
sphere <- matrix(rnorm(3 * 25), 25, 3)
sphere <- rbind(sphere / sqrt(rowSums(sphere^2)), c(0, 0, 1), c(0, 0, -1), c(1, 0, 0), c(0, -1, 0))
moll_globe <- cbind(runif(30, -18020, 18020), runif(30, -9010, 9010))
moll_norm <- cbind(runif(20, -2, 2), runif(20, -1, 1))
britain <- cbind(runif(15, -6, 2), runif(15, 50, 58))
utm30 <- sf::sf_project(pts = britain, from = sf::st_crs("EPSG:4326"), to = sf::st_crs("EPSG:32630"))
geocentric <- sf::sf_project(pts = cbind(britain, 0), from = sf::st_crs("EPSG:4326"), to = sf::st_crs("EPSG:4978"))
make_crs <- function(s) {
    if (is.null(s)) return(NULL)
    if (isTRUE(s$sf)) return(sf::st_crs(s$spec))
    fm_crs(s$spec, oblique = s$oblique)
}
spec <- function(spec, oblique = NULL, sf = FALSE) list(spec = spec, oblique = oblique, sf = sf)
cases <- list(
    longlat_sphere = list(lonlat, spec("longlat_norm"), spec("sphere")),
    sphere_longlat = list(sphere, spec("sphere"), spec("longlat_norm")),
    sphere_globe = list(sphere, spec("sphere"), spec("globe")),
    sphere_longlat_globe = list(sphere, spec("sphere"), spec("longlat_globe")),
    globe_mollweide = list(lonlat, spec("longlat_globe"), spec("mollweide_globe")),
    globe_lambert = list(lonlat, spec("longlat_globe"), spec("lambert_globe")),
    globe_hammer = list(lonlat, spec("longlat_globe"), spec("hammer_globe")),
    mollweide_globe_longlat = list(moll_globe, spec("mollweide_globe"), spec("longlat_globe")),
    mollweide_norm_sphere = list(moll_norm, spec("mollweide_norm"), spec("sphere")),
    sphere_mollweide_norm = list(sphere, spec("sphere"), spec("mollweide_norm")),
    longlat_sphere_oblique = list(lonlat, spec("longlat_norm"), spec("sphere", c(10, 20, 30, 40))),
    oblique_sphere_globe = list(sphere, spec("sphere", c(-30, 15, 0, 5)), spec("longlat_globe")),
    oblique_both = list(lonlat, spec("longlat_globe", c(20, 10)), spec("mollweide_globe", c(-40, 0, 10))),
    wgs84_utm = list(britain, spec("EPSG:4326"), spec("EPSG:32630")),
    utm_wgs84 = list(utm30, spec("EPSG:32630"), spec("EPSG:4326")),
    wgs84_utm_km = list(britain, spec("EPSG:4326"), spec("+proj=utm +zone=30 +datum=WGS84 +units=km +no_defs")),
    wgs84_bng = list(britain, spec("EPSG:4326"), spec("EPSG:27700")),
    wgs84_bng_sf = list(britain, spec("EPSG:4326", sf = TRUE), spec("EPSG:27700", sf = TRUE)),
    sphere_wgs84 = list(sphere, spec("sphere"), spec("EPSG:4326")),
    geocentric_sphere = list(geocentric, spec("EPSG:4978"), spec("sphere")))
transform <- lapply(cases, function(k) {
    out <- fm_transform(k[[1]], crs = make_crs(k[[3]]), crs0 = make_crs(k[[2]]))
    list(points = golden_matrix(k[[1]]), from = k[[2]], to = k[[3]], output = golden_matrix(out))
})
## The datum shift fmesher drops: sf's own transformation.
bng_sf <- golden_matrix(sf::sf_project(pts = britain, from = sf::st_crs("EPSG:4326"), to = sf::st_crs("EPSG:27700")))

## sf polygons go through sf's st_transform: no bounds, no oblique rotation,
## no path through the unit sphere (between longlat_norm and the globe it
## fails).
ring <- rbind(c(-20, -10), c(30, -10), c(30, 40), c(-20, 40), c(-20, -10))
transform_polygon <- function(crs0, crs1)
    golden_matrix(sf::st_coordinates(fm_transform(sf::st_sfc(sf::st_polygon(list(ring)), crs = crs0), crs = crs1))[, 1:2])
polygons <- list(ring = golden_matrix(ring),
                 mollweide = transform_polygon(fm_crs("longlat_globe"), fm_crs("mollweide_globe")),
                 oblique = transform_polygon(fm_crs("longlat_norm"), fm_crs("longlat_norm", oblique = c(30, 0))),
                 utm = transform_polygon(fm_crs("EPSG:4326"), fm_crs("EPSG:32630")),
                 globe_fails = inherits(try(transform_polygon(fm_crs("longlat_norm"), fm_crs("mollweide_globe")),
                                            silent = TRUE), "try-error"))

## Meshes, segments and lattices.
globe <- fm_rcdt_2d_inla(globe = 3, crs = fm_crs("sphere"))
globe_km <- fm_transform(globe, crs = fm_crs("globe"))
planar <- fm_mesh_2d_inla(loc = utm30, max.edge = 1e5, crs = fm_crs("EPSG:32630"))
planar_wgs84 <- fm_transform(planar, crs = fm_crs("EPSG:4326"))
segm <- fm_segm(britain[c(1:6, 1), ], is.bnd = TRUE, crs = fm_crs("EPSG:4326"))
segm_utm <- fm_transform(segm, crs = fm_crs("EPSG:32630"))
lattice <- fm_lattice_2d(dims = c(9, 7), crs = fm_crs("mollweide_globe"))
lattice_sphere <- fm_transform(lattice, crs = fm_crs("sphere"))
evaluator <- fm_evaluator(globe, lattice = lattice)
## A lattice in another CRS than a planar mesh's: fmesher intersects the CRS's
## bounds with the vertices' range in the mesh's coordinates.
planar_lattice <- fm_evaluator_lattice(planar, crs = fm_crs("EPSG:4326"), dims = c(5, 4))
meshes <- list(
    globe = list(loc = golden_matrix(globe$loc), tv = golden_matrix(globe$graph$tv),
                 km = golden_matrix(globe_km$loc), manifold = globe_km$manifold),
    planar = list(loc = golden_matrix(planar$loc), tv = golden_matrix(planar$graph$tv),
                  wgs84 = golden_matrix(planar_wgs84$loc), manifold = planar_wgs84$manifold),
    segm = list(loc = golden_matrix(segm$loc), idx = golden_matrix(segm$idx), utm = golden_matrix(segm_utm$loc)),
    lattice = list(x = golden_vec(lattice$x), y = golden_vec(lattice$y), loc = golden_matrix(lattice$loc),
                   segm = golden_matrix(lattice$segm$loc), sphere = golden_matrix(lattice_sphere$loc),
                   segm_sphere = golden_matrix(lattice_sphere$segm$loc)),
    evaluator = list(A = golden_sparse(evaluator$proj$A), ok = golden_vec(evaluator$proj$ok)),
    planar_lattice = list(x = golden_vec(planar_lattice$x), y = golden_vec(planar_lattice$y)))

manifold <- lapply(list(R1 = matrix(1:3, 3, 1), R2 = britain, R2z = cbind(britain, 0), S2 = sphere,
                        R3 = matrix(rnorm(12), 4, 3)),
                   function(x) list(points = golden_matrix(x), manifold = fm_detect_manifold(x)))

write_golden("fm_crs",
             inputs = list(specs = specs),
             output = list(wkt = wkt, crs = crs, bounds = bounds, transform = transform, bng_sf = bng_sf,
                           polygons = polygons, meshes = meshes, manifold = manifold),
             description = "fmesher's CRS tools (fm_crs, fm_wkt_*, fm_crs_bounds) and fm_transform")
