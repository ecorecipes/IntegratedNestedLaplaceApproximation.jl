## fmesher's planar meshes from its R side: fm_mesh_2d_inla (points, loc.domain,
## offsets, n, max.edge, min.angle, cutoff, max.n, max.n.strict, given and
## default boundaries in one or two layers, holes, several parts, interior
## lines) and fm_rcdt_2d_inla (extend, refine, lattice, quality.spec), with the
## meshes of vignettes 05 (SPDEtoy), 17 (spde book) and 18 (Piemonte). The
## boundaries and interior lines are stored as fmesher's segments (loc, idx,
## grp), from which mesh_2d is called with the same arguments; the meshes'
## own segments (mesh$segm: indices into the vertices, and groups) are stored
## too. (The cases' argument lists are matched exactly: `args[["loc"]]`, not
## R's partial `args$loc`.)
##
## With FMESHER_MESH_VARIANT=exact_predicates, the script runs fmesher's
## `fixes` with all its fixes (golden_io.R's FMESHER_FIXES_BUILD
## Rlib-fmesher-fixes-all, from test/reference/build_fmesher/build.sh): robust
## predicates and the in-circle determinant's sign as the Delaunay test
## (upstream reports fmesher/006 and 016). It writes
## fm_mesh_2d_exact_predicates.json instead: the cases whose meshes differ from
## fm_mesh_2d.json's (the reference build's), and a mesh of points on a 1e-4
## scale (which the reference build never finishes), the reference for
## exact_predicates = true.
if (Sys.getenv("FMESHER_MESH_VARIANT") == "exact_predicates" && !nzchar(Sys.getenv("FMESHER_FIXES_BUILD"))) {
    Sys.setenv(FMESHER_FIXES_BUILD = "Rlib-fmesher-fixes-all")
}
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261130)

golden_segm <- function(s) {
    if (is.null(s)) return(list(given = FALSE))
    list(given = TRUE, loc = golden_matrix(s$loc[, 1:2, drop = FALSE]), idx = golden_matrix(s$idx),
         grp = if (is.null(s$grp)) NULL else golden_vec(s$grp), is_bnd = all(fm_is_bnd(s)))
}
golden_segm_idx <- function(s) list(idx = golden_matrix(s$idx), grp = golden_vec(s$grp))
golden_mesh <- function(m) list(loc = golden_matrix(m$loc[, 1:2]), tv = golden_matrix(m$graph$tv), n = m$n,
                                idx_loc = if (is.null(m$idx$loc)) NULL else golden_vec(m$idx$loc),
                                bnd = golden_segm_idx(m$segm$bnd), int = golden_segm_idx(m$segm$int))

mesh_cases <- list()
mesh_case <- function(.name, ..., boundary = NULL, interior = NULL) {
    args <- list(...)
    m <- do.call(fm_mesh_2d_inla, c(args, list(boundary = boundary, interior = interior)))
    message(.name, ": ", m$n, " vertices, ", nrow(m$graph$tv), " triangles")
    layers <- if (is.null(boundary)) list() else if (inherits(boundary, "fm_segm")) list(boundary) else boundary
    mesh_cases[[length(mesh_cases) + 1L]] <<- list(
        name = .name,
        inputs = drop_null(list(
            loc = if (is.null(args[["loc"]])) NULL else golden_matrix(args[["loc"]]),
            loc_domain = if (is.null(args[["loc.domain"]])) NULL else golden_matrix(args[["loc.domain"]]),
            boundary = lapply(layers, golden_segm),
            interior = if (is.null(interior)) NULL else golden_segm(interior),
            offset = args[["offset"]], n = args[["n"]], max_edge = args[["max.edge"]], min_angle = args[["min.angle"]],
            cutoff = args[["cutoff"]], max_n = args[["max.n"]], max_n_strict = args[["max.n.strict"]])),
        output = golden_mesh(m))
}

pts <- matrix(runif(60), ncol = 2)
square <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
sq_segm <- fm_segm(loc = square, is.bnd = TRUE)
big <- matrix(c(-1, -1, 2, -1, 2, 2, -1, 2), ncol = 2, byrow = TRUE)
hole <- cbind(0.5 + 0.2 * cos(seq(0, 2 * pi, length.out = 7)[-7]), 0.5 - 0.2 * sin(seq(0, 2 * pi, length.out = 7)[-7]))
holed <- fm_segm_join(list(fm_segm(loc = square, grp = 1L, is.bnd = TRUE), fm_segm(loc = hole, grp = 1L, is.bnd = TRUE)))
line <- fm_segm(loc = rbind(c(0.2, 0.3), c(0.5, 0.6), c(0.8, 0.4)), is.bnd = FALSE)

## Points, with default boundaries.
mesh_case("points_one", loc = pts, max.edge = 0.1)
mesh_case("points_two", loc = pts, max.edge = c(0.1, 0.3), offset = c(0.1, 0.3))
mesh_case("points_default_offsets", loc = pts, max.edge = c(0.08, 0.25))
mesh_case("points_n", loc = pts, max.edge = c(0.1, 0.4), offset = c(-0.1, 0.3), n = c(6, 12))
mesh_case("points_min_angle", loc = pts, max.edge = c(0.1, 0.4), min.angle = c(30, 21))
mesh_case("points_no_max_edge", loc = pts, offset = c(0.1, 0.3))
mesh_case("cutoff", loc = rbind(pts, pts[1:10, ] + 1e-3), max.edge = c(0.1, 0.3), cutoff = 0.01)
mesh_case("cutoff_zero", loc = rbind(pts, pts[1:5, ]), max.edge = c(0.15, 0.3), cutoff = 0)
mesh_case("max_n", loc = pts, max.edge = c(0.02, 0.1), max.n = c(200, 100))
mesh_case("max_n_one", loc = pts, max.edge = c(0.02, 0.05), max.n = 300)
mesh_case("max_n_strict", loc = pts, max.edge = c(0.02, 0.1), max.n.strict = c(150, 100))
mesh_case("max_n_strict_one", loc = pts, max.edge = c(0.03, 0.08), max.n.strict = 200)
mesh_case("domain_and_points", loc = pts, loc.domain = rbind(c(-0.5, -0.5), c(1.5, 1.5)), max.edge = 0.2)
mesh_case("interior", loc = pts, max.edge = c(0.1, 0.3), interior = line)

## Given boundaries: one layer, a hole, two layers, a default outer layer,
## several parts, interior lines.
mesh_case("boundary", loc = pts, max.edge = 0.1, boundary = sq_segm)
mesh_case("boundary_hole", loc = pts, max.edge = 0.15, boundary = holed)
mesh_case("boundary_two_layers", loc = pts, max.edge = c(0.15, 0.5), boundary = list(holed, fm_segm(loc = big, is.bnd = TRUE)))
mesh_case("boundary_default_outer", loc = pts, max.edge = c(0.1, 0.3), offset = c(0.1, 0.4), boundary = list(sq_segm, NULL))
mesh_case("boundary_parts", max.edge = 0.3,
          boundary = fm_segm_join(list(fm_segm(loc = square, is.bnd = TRUE), fm_segm(loc = square + 2, is.bnd = TRUE))))
mesh_case("boundary_interior", loc = pts, max.edge = 0.1, boundary = sq_segm, interior = line)
hull <- fm_nonconvex_hull(pts, convex = 0.1, format = "fm")
mesh_case("hull", loc = pts, max.edge = c(0.05, 0.2), boundary = hull)

## Vignette 05: the SPDEtoy mesh.
domain <- cbind(c(0, 1, 1, 0.7, 0), c(0, 0, 0.7, 1, 1))
mesh_case("vignette05_spdetoy", loc.domain = domain, max.edge = c(0.092, 0.2))

## Vignette 17: the spde book's meshes (rainfall, leukaemia, space-time).
v57 <- file.path("vignettes", "57_spacetime_spde")   # old 17's parana.csv coordinates, as text, row for row
parana <- read.csv(file.path(v57, "parana_stations.csv"))
coords <- cbind(parana$longitude, parana$latitude)
mesh_case("vignette17_rain", loc = coords, max.edge = c(0.3, 1), offset = c(1e-5, 1.5), cutoff = 0.1,
          boundary = fm_nonconvex_hull(coords, convex = 0.3, concave = 0.3, format = "fm"))
v41 <- file.path("vignettes", "41_spatial_survival")   # old 17's leuk.csv and nwengland.csv, byte for byte
leuk <- read.csv(file.path(v41, "leuk.csv"))
outline <- read.csv(file.path(v41, "nwengland.csv"))
inner <- fm_nonconvex_hull(as.matrix(outline[, c("x", "y")]), convex = 0.03, concave = 0.1, resolution = 50, format = "fm")
outer <- fm_nonconvex_hull(as.matrix(outline[, c("x", "y")]), convex = 0.25, format = "fm")
mesh_case("vignette17_leuk", loc = cbind(leuk$xcoord, leuk$ycoord), max.edge = c(0.05, 0.2), cutoff = 0.02,
          boundary = list(inner, outer))
mesh_case("vignette17_spacetime", max.edge = c(0.7, 0.7), cutoff = 0.35, offset = c(-0.05, -0.05),
          boundary = fm_nonconvex_hull(coords, convex = -0.03, concave = -0.05, resolution = c(100, 100), format = "fm"))

## Vignette 18 (now 57): the Piemonte mesh (data from the vignette's download).
v18 <- file.path("vignettes", "57_spacetime_spde")
url <- "https://inla.r-inla-download.org/r-inla.org/case-studies/Cameletti2012/"
for (f in c("coordinates.csv", "Piemonte_borders.csv")) {
    if (!file.exists(file.path(v18, f))) download.file(paste0(url, f), file.path(v18, f), quiet = TRUE)
}
station_xy <- as.matrix(read.csv(file.path(v18, "coordinates.csv"))[, c("UTMX", "UTMY")])
borders <- as.matrix(read.csv(file.path(v18, "Piemonte_borders.csv")))
mesh_case("vignette18_piemonte", loc = station_xy, loc.domain = borders, offset = c(10, 140),
          max.edge = c(50, 1000), min.angle = c(26, 21), cutoff = 0)

## fm_rcdt_2d_inla: extensions, refinement, lattices and per-point limits.
rcdt_cases <- list()
rcdt_case <- function(.name, ..., boundary = NULL, interior = NULL, lattice = NULL) {
    args <- list(...)
    m <- do.call(fm_rcdt_2d_inla, c(args, list(boundary = boundary, interior = interior, lattice = lattice)))
    message(.name, ": ", m$n, " vertices, ", nrow(m$graph$tv), " triangles")
    rcdt_cases[[length(rcdt_cases) + 1L]] <<- list(
        name = .name,
        inputs = drop_null(list(
            loc = if (is.null(args[["loc"]])) NULL else golden_matrix(args[["loc"]]),
            boundary = if (is.null(boundary)) NULL else golden_segm(boundary),
            interior = if (is.null(interior)) NULL else golden_segm(interior),
            lattice = if (is.null(lattice)) NULL else list(x = golden_vec(lattice$x), y = golden_vec(lattice$y)),
            extend = args[["extend"]], refine = args[["refine"]], cutoff = args[["cutoff"]], quality = args[["quality.spec"]])),
        output = golden_mesh(m))
}
rcdt_case("rcdt_points", loc = pts)
rcdt_case("rcdt_extend", loc = pts, extend = list(n = 6, offset = 0.2), refine = list(min.angle = 25, max.edge = 0.15))
rcdt_case("rcdt_refine_default", loc = pts, refine = TRUE)
rcdt_case("rcdt_boundary", loc = pts, boundary = sq_segm, interior = line, extend = FALSE, refine = list(max.edge = 0.1))
rcdt_case("rcdt_quality", loc = pts, boundary = sq_segm, refine = list(max.edge = 0.3),
          quality.spec = list(segm = 0.05, loc = seq(0.02, 0.3, length.out = 30)))
lat <- fm_lattice_2d(x = seq(0, 1, length.out = 6), y = seq(0, 2, length.out = 5))
rcdt_case("rcdt_lattice", extend = FALSE, refine = list(max.edge = 0.3), lattice = lat)
rcdt_case("rcdt_lattice_points", loc = pts * 2, refine = list(max.edge = 0.4), lattice = lat)

## The points of vignette 17's non-convex hulls, to build them natively.
hull_points <- list(parana = golden_matrix(coords), nwengland = golden_matrix(as.matrix(outline[, c("x", "y")])))

if (Sys.getenv("FMESHER_MESH_VARIANT") == "exact_predicates") {
    ## The points of upstream report fmesher/016, on a 1e-4 scale.
    unit <- matrix(c(0.12, 0.81, 0.94, 0.33, 0.48, 0.27, 0.66, 0.92, 0.05, 0.44, 0.71, 0.58, 0.29, 0.06, 0.88, 0.71),
                   ncol = 2, byrow = TRUE)
    mesh_case("points_small_scale", loc = 1e-4 * unit, max.edge = 0.15e-4)
    official <- jsonlite::fromJSON(file.path("test", "reference", "golden", "fm_mesh_2d.json"), simplifyVector = FALSE)
    official <- c(official$output$mesh, official$output$rcdt)
    num <- function(m) as.numeric(unlist(m$data))
    differs <- function(case) {
        off <- Filter(function(o) identical(o$name[[1]], case$name), official)
        same <- function(k) identical(num(off[[1]]$output[[k]]), as.numeric(unlist(case$output[[k]]$data)))
        length(off) == 0 || !same("loc") || !same("tv") ||
            !identical(num(off[[1]]$output$bnd$idx), as.numeric(unlist(case$output$bnd$idx$data))) ||
            !identical(num(off[[1]]$output$int$idx), as.numeric(unlist(case$output$int$idx$data)))
    }
    mesh_cases <- Filter(differs, mesh_cases)
    rcdt_cases <- Filter(differs, rcdt_cases)
    message("cases differing from fm_mesh_2d.json's: ",
            paste(vapply(c(mesh_cases, rcdt_cases), `[[`, "", "name"), collapse = ", "))
    write_golden("fm_mesh_2d_exact_predicates", inputs = list(mesh = length(mesh_cases), rcdt = length(rcdt_cases)),
                 output = list(mesh = mesh_cases, rcdt = rcdt_cases),
                 description = paste("fm_mesh_2d_inla and fm_rcdt_2d_inla meshes with fmesher's robust predicates and",
                                     "sign-based Delaunay test (ecorecipes/fmesher fixes, with 006 and 016): the cases of",
                                     "fm_mesh_2d.json whose meshes differ, and points on a 1e-4 scale"))
} else {
    write_golden("fm_mesh_2d", inputs = list(mesh = length(mesh_cases), rcdt = length(rcdt_cases), hull_points = hull_points),
                 output = list(mesh = mesh_cases, rcdt = rcdt_cases),
                 description = "fm_mesh_2d_inla and fm_rcdt_2d_inla meshes, with the vignettes' meshes")
}
