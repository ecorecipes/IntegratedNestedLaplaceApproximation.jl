## fmesher's meshes on the sphere: fm_mesh_2d_inla and fm_rcdt_2d_inla with
## points on the unit sphere (one and two layers, offsets, boundaries, interior
## lines, cutoff, max.n, points around the whole sphere), with a geocentric
## crs (sf points in longitude and latitude, meshed on the unit sphere and
## transformed into "sphere" or "globe"), fm_rcdt_2d_inla's globe points, and
## fm_refine of a spherical mesh. fmesher meshes geocentric CRSs on the unit
## sphere, so lengths (max.edge, offset, cutoff) are in radians there.
## Boundaries and interior lines are stored with their three coordinates.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})
set.seed(20261201)

lonlat <- function(lon, lat) {
    lon <- lon * pi / 180
    lat <- lat * pi / 180
    cbind(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat))
}
golden_segm3 <- function(s) {
    if (is.null(s)) return(list(given = FALSE))
    list(given = TRUE, loc = golden_matrix(s$loc), idx = golden_matrix(s$idx),
         grp = if (is.null(s$grp)) NULL else golden_vec(s$grp), is_bnd = all(fm_is_bnd(s)))
}
golden_segm_idx <- function(s) list(idx = golden_matrix(s$idx), grp = golden_vec(s$grp))
golden_mesh <- function(m) list(loc = golden_matrix(m$loc), tv = golden_matrix(m$graph$tv), n = m$n,
                                manifold = fm_manifold(m),
                                idx_loc = if (is.null(m$idx$loc)) NULL else golden_vec(m$idx$loc),
                                bnd = golden_segm_idx(m$segm$bnd), int = golden_segm_idx(m$segm$int),
                                crs_wkt = if (fm_crs_is_null(fm_crs(m))) NULL else fm_crs(m)$wkt)

mesh_cases <- list()
mesh_case <- function(.name, ..., boundary = NULL, interior = NULL, crs = NULL, points_crs = NULL, lonlat_points = NULL) {
    args <- list(...)
    loc <- args[["loc"]]
    if (!is.null(lonlat_points)) {
        loc <- st_as_sf(data.frame(x = lonlat_points[, 1], y = lonlat_points[, 2]), coords = c("x", "y"),
                        crs = points_crs)
    }
    m <- do.call(fm_mesh_2d_inla, c(args[names(args) != "loc"],
                                    list(loc = loc, boundary = boundary, interior = interior,
                                         crs = if (is.null(crs)) NULL else fm_crs(crs))))
    message(.name, ": ", m$n, " vertices, ", nrow(m$graph$tv), " triangles, ", fm_manifold(m))
    layers <- if (is.null(boundary)) list() else if (inherits(boundary, "fm_segm")) list(boundary) else boundary
    mesh_cases[[length(mesh_cases) + 1L]] <<- list(
        name = .name,
        inputs = drop_null(list(
            loc = if (is.null(args[["loc"]])) NULL else golden_matrix(args[["loc"]]),
            lonlat = if (is.null(lonlat_points)) NULL else golden_matrix(lonlat_points),
            points_crs = points_crs, crs = crs,
            loc_domain = if (is.null(args[["loc.domain"]])) NULL else golden_matrix(args[["loc.domain"]]),
            boundary = lapply(layers, golden_segm3),
            interior = if (is.null(interior)) NULL else golden_segm3(interior),
            offset = args[["offset"]], n = args[["n"]], max_edge = args[["max.edge"]], min_angle = args[["min.angle"]],
            cutoff = args[["cutoff"]], max_n = args[["max.n"]], max_n_strict = args[["max.n.strict"]])),
        output = golden_mesh(m))
    invisible(m)
}

cap_ll <- cbind(runif(30, -30, 30), runif(30, 20, 60))
cap <- lonlat(cap_ll[, 1], cap_ll[, 2])
bnd <- fm_segm(loc = lonlat(c(-20, 20, 25, 0, -25), c(25, 25, 50, 62, 50)), is.bnd = TRUE)
line <- fm_segm(loc = lonlat(c(-10, 0, 10), c(40, 45, 40)), is.bnd = FALSE)
u <- matrix(rnorm(150), ncol = 3)
global <- u / sqrt(rowSums(u^2))

## Points on the unit sphere, without a crs.
m1 <- mesh_case("sphere_points", loc = cap, max.edge = 0.2)
mesh_case("sphere_points_two", loc = cap, max.edge = c(0.1, 0.3))
mesh_case("sphere_offsets", loc = cap, max.edge = c(0.1, 0.3), offset = c(0.1, 0.5), n = c(6, 12))
mesh_case("sphere_min_angle", loc = cap, max.edge = c(0.1, 0.3), min.angle = c(30, 21))
mesh_case("sphere_cutoff", loc = rbind(cap, cap[1:8, ] + 1e-4), max.edge = c(0.1, 0.3), cutoff = 0.01)
mesh_case("sphere_max_n", loc = cap, max.edge = c(0.02, 0.1), max.n = c(300, 200))
mesh_case("sphere_domain", loc = cap, loc.domain = lonlat(c(-40, 40, 40, -40), c(10, 10, 70, 70)), max.edge = 0.2)
mesh_case("sphere_boundary", loc = cap, boundary = bnd, max.edge = 0.1)
mesh_case("sphere_boundary_two", loc = cap, boundary = list(bnd, NULL), max.edge = c(0.1, 0.3))
mesh_case("sphere_interior", loc = cap, interior = line, max.edge = 0.1)
mesh_case("sphere_global", loc = global, max.edge = 0.3)
## A geocentric crs: sf points in longitude and latitude.
mesh_case("sphere_crs_sphere", lonlat_points = cap_ll, points_crs = "EPSG:4326", crs = "sphere", max.edge = 0.2)
mesh_case("sphere_crs_globe", lonlat_points = cap_ll, points_crs = "EPSG:4326", crs = "globe", max.edge = c(0.1, 0.3))
mesh_case("sphere_crs_globe_matrix", loc = cap, crs = "globe", max.edge = 0.2)

## fm_rcdt_2d_inla: globe points, refinement, boundaries.
rcdt_cases <- list()
rcdt_case <- function(.name, ..., boundary = NULL, interior = NULL, globe = NULL, crs = NULL) {
    args <- list(...)
    m <- do.call(fm_rcdt_2d_inla, c(args, list(boundary = boundary, interior = interior, globe = globe,
                                               crs = if (is.null(crs)) NULL else fm_crs(crs))))
    message(.name, ": ", m$n, " vertices, ", nrow(m$graph$tv), " triangles, ", fm_manifold(m))
    rcdt_cases[[length(rcdt_cases) + 1L]] <<- list(
        name = .name,
        inputs = drop_null(list(
            loc = if (is.null(args[["loc"]])) NULL else golden_matrix(args[["loc"]]),
            boundary = if (is.null(boundary)) NULL else golden_segm3(boundary),
            interior = if (is.null(interior)) NULL else golden_segm3(interior),
            globe = globe, crs = crs, extend = args[["extend"]], refine = args[["refine"]], cutoff = args[["cutoff"]])),
        output = golden_mesh(m))
}
rcdt_case("globe_3", globe = 3)
rcdt_case("globe_points_refined", loc = cap, globe = 2, refine = list(max.edge = 0.3))
rcdt_case("sphere_rcdt_refine", loc = cap, extend = list(n = 8, offset = -0.1), refine = list(min.angle = 25, max.edge = 0.15))
rcdt_case("sphere_rcdt_boundary", loc = cap, boundary = bnd, interior = line, extend = FALSE, refine = list(max.edge = 0.1))
rcdt_case("sphere_rcdt_globe_crs", loc = cap, refine = list(max.edge = 0.2), crs = "globe")

## fm_refine of a spherical mesh.
refined <- fm_refine(m1, refine = list(max.edge = 0.08))
message("sphere_refine: ", refined$n, " vertices")
refine_cases <- list(list(name = "sphere_refine", inputs = list(mesh = "sphere_points", refine = list(max.edge = 0.08)),
                          output = golden_mesh(refined)))

write_golden("fm_mesh_2d_sphere",
             inputs = list(mesh = length(mesh_cases), rcdt = length(rcdt_cases), refine = length(refine_cases)),
             output = list(mesh = mesh_cases, rcdt = rcdt_cases, refine = refine_cases),
             description = "fm_mesh_2d_inla, fm_rcdt_2d_inla and fm_refine meshes on the sphere")
