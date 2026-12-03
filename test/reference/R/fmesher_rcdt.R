## fmesher's mesh generator, called directly: fmesher:::fmesher_rcdt() with
## explicit boundary and interior segments (0-based indices, as fm_rcdt_2d_inla
## passes them), for the port in src/spde/fmesher (FmesherRCDT). Each case
## stores the inputs and fmesher's outputs: vertices, triangles, neighbours,
## segments with their groups and the input points' vertices.
##
## With FMESHER_RCDT_VARIANT=exactinit, the script runs fmesher's `reference`
## with fix/006, its predicates initialised by exactinit() (upstream report
## fmesher/006; golden_io.R's FMESHER_FIXES_BUILD Rlib-fmesher-exactinit, from
## test/reference/build_fmesher/build.sh), and writes
## fmesher_rcdt_exactinit.json instead: the cases whose meshes differ from
## fmesher_rcdt.json's (the reference build's), the reference for
## ExactNumerics.
if (Sys.getenv("FMESHER_RCDT_VARIANT") == "exactinit" && !nzchar(Sys.getenv("FMESHER_FIXES_BUILD"))) {
    Sys.setenv(FMESHER_FIXES_BUILD = "Rlib-fmesher-exactinit")
}
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261130)

rcdt_case <- function(name, loc, options = list(), boundary = NULL, interior = NULL,
                      boundary_grp = NULL, interior_grp = NULL, tv = NULL) {
    if (ncol(loc) == 2) loc <- cbind(loc, 0)
    opts <- modifyList(list(cutoff = 1e-12, delaunay = TRUE), options)
    as_idx <- function(x) if (is.null(x)) NULL else matrix(as.integer(x), nrow = NROW(x))
    r <- fmesher:::fmesher_rcdt(options = opts, loc = loc, tv = as_idx(tv),
                                boundary = as_idx(boundary), interior = as_idx(interior),
                                boundary_grp = if (is.null(boundary_grp)) NULL else as.integer(boundary_grp),
                                interior_grp = if (is.null(interior_grp)) NULL else as.integer(interior_grp))
    message(name, ": ", nrow(r$s), " vertices, ", nrow(r$tv), " triangles")
    list(name = name,
         inputs = drop_null(list(loc = golden_matrix(loc), options = opts,
                                 boundary = golden_matrix(as_idx(boundary)),
                                 interior = golden_matrix(as_idx(interior)),
                                 boundary_grp = boundary_grp, interior_grp = interior_grp,
                                 tv = golden_matrix(as_idx(tv)))),
         output = list(s = golden_matrix(r$s), tv = golden_matrix(r$tv), tt = golden_matrix(r$tt),
                       tti = golden_matrix(r$tti), idx = golden_vec(r$idx),
                       segm_bnd_idx = golden_matrix(r$segm.bnd.idx), segm_bnd_grp = golden_vec(r$segm.bnd.grp),
                       segm_int_idx = golden_matrix(r$segm.int.idx), segm_int_grp = golden_vec(r$segm.int.grp),
                       manifold = r$manifold))
}

## A closed polygon as a 0-based segment matrix, starting at `offset`.
ring <- function(k, offset = 0L) cbind(offset + seq_len(k) - 1L, offset + c(seq_len(k - 1L), 0L))

unit_square <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
pts <- matrix(runif(60), ncol = 2)
many <- matrix(runif(800), ncol = 2)

cases <- list()
add <- function(x) cases[[length(cases) + 1L]] <<- x

## Points only: the convex enclosure, without and with refinement.
add(rcdt_case("points", pts))
add(rcdt_case("points_cet16", pts, list(cet_sides = 16L, cet_margin = -0.05)))
add(rcdt_case("points_refined", pts, list(cet_sides = 16L, rcdt_min_angle = 21, rcdt_max_edge = 0.15)))
add(rcdt_case("points_many", many, list(rcdt_min_angle = 25, rcdt_max_edge = 0.08)))

## A boundary with points inside and outside, refined.
add(rcdt_case("boundary", rbind(unit_square, pts * 1.2 - 0.1), list(rcdt_min_angle = 21, rcdt_max_edge = 0.12),
              boundary = ring(4)))
## A boundary as a chain of indices, with a group label.
add(rcdt_case("boundary_chain", rbind(unit_square, pts), list(rcdt_max_edge = 0.2),
              boundary = c(0:3, 0), boundary_grp = 3L))

## A hole: the outer ring counter-clockwise, the inner one clockwise, two groups.
hole <- cbind(0.5 + 0.2 * cos(seq(0, 2 * pi, length.out = 9)[-9]), 0.5 - 0.2 * sin(seq(0, 2 * pi, length.out = 9)[-9]))
add(rcdt_case("hole", rbind(unit_square, hole, pts), list(rcdt_min_angle = 21, rcdt_max_edge = 0.1),
              boundary = rbind(ring(4), ring(8, 4L)), boundary_grp = c(rep(1L, 4), rep(2L, 8))))

## Interior segments: a polyline, crossing segments and a point on a segment.
add(rcdt_case("interior", rbind(unit_square, c(0.2, 0.2), c(0.5, 0.6), c(0.8, 0.3), c(0.2, 0.8), c(0.8, 0.8),
                                c(0.35, 0.4), pts),
              list(rcdt_min_angle = 21, rcdt_max_edge = 0.1),
              boundary = ring(4), interior = rbind(c(4, 5), c(5, 6), c(7, 8), c(4, 8)),
              interior_grp = c(5L, 5L, 6L, 7L)))
add(rcdt_case("interior_crossing", rbind(unit_square, c(0.1, 0.5), c(0.9, 0.5), c(0.5, 0.1), c(0.5, 0.9), c(0.3, 0.5)),
              list(rcdt_max_edge = 0.15), boundary = ring(4), interior = rbind(c(4, 5), c(6, 7))))

## Cutoff merges near-duplicate points; segment ends follow.
close <- rbind(pts, pts[1:10, ] + 1e-3, pts[11:15, ] + 2e-2)
add(rcdt_case("cutoff", rbind(unit_square, close), list(cutoff = 0.03, rcdt_max_edge = 0.12), boundary = ring(4)))
add(rcdt_case("cutoff_duplicates", rbind(pts, pts[c(3, 7, 7), ]), list(rcdt_max_edge = 0.2)))

## Vertex limits: max.n.strict (n0) and max.n (n1).
add(rcdt_case("max_n0", pts, list(rcdt_min_angle = 21, rcdt_max_edge = 0.02, rcdt_max_n0 = 150L)))
add(rcdt_case("max_n1", pts, list(rcdt_min_angle = 21, rcdt_max_edge = 0.02, rcdt_max_n1 = 200L)))

## Per-point edge length limits.
add(rcdt_case("quality", rbind(unit_square, pts), list(rcdt_max_edge = 0.3, quality = c(rep(0.3, 4), seq(0.03, 0.3, length.out = 30))),
              boundary = ring(4)))

## A regular lattice: co-circular points everywhere.
grid <- as.matrix(expand.grid(seq(0, 1, by = 0.1), seq(0, 1, by = 0.1)))
add(rcdt_case("lattice", grid, list(rcdt_max_edge = 0.3)))
add(rcdt_case("lattice_refined", grid, list(rcdt_min_angle = 21, rcdt_max_edge = 0.07)))
igrid <- as.matrix(expand.grid(0:6, 0:6))
add(rcdt_case("lattice_integer", igrid, list(rcdt_max_edge = 2)))

## A non-convex boundary and collinear points.
L <- matrix(c(0, 0, 2, 0, 2, 1, 1, 1, 1, 2, 0, 2), ncol = 2, byrow = TRUE)
add(rcdt_case("nonconvex", rbind(L, cbind(seq(0.1, 1.9, by = 0.2), 0.5)), list(rcdt_min_angle = 25, rcdt_max_edge = 0.25),
              boundary = ring(6)))

## Large coordinates (metres) and small ones.
add(rcdt_case("utm", cbind(500000 + 2e4 * pts[, 1], 6e6 + 1e4 * pts[, 2]), list(rcdt_max_edge = 3000, cet_sides = 16L)))
add(rcdt_case("small", 1e-2 * pts, list(rcdt_max_edge = 1.5e-3)))

if (Sys.getenv("FMESHER_RCDT_VARIANT") == "exactinit") {
    official <- jsonlite::fromJSON(file.path("test", "reference", "golden", "fmesher_rcdt.json"), simplifyVector = FALSE)
    differs <- vapply(cases, function(case) {
        off <- Filter(function(o) identical(o$name[[1]], case$name), official$output)[[1]]
        num <- function(m) as.numeric(unlist(m$data))
        !identical(num(off$output$s), as.numeric(case$output$s$data)) ||
            !identical(num(off$output$tv), as.numeric(case$output$tv$data))
    }, logical(1))
    message("cases differing from fmesher_rcdt.json's: ", paste(vapply(cases[differs], `[[`, "", "name"), collapse = ", "))
    write_golden("fmesher_rcdt_exactinit", inputs = list(cases = sum(differs)), output = cases[differs],
                 description = "fmesher:::fmesher_rcdt() with exactinit() run (ecorecipes/fmesher reference with fix/006): the cases of fmesher_rcdt.json whose meshes differ")
} else {
    write_golden("fmesher_rcdt", inputs = list(cases = length(cases)), output = cases,
                 description = "fmesher:::fmesher_rcdt() on points, boundaries, holes, interior segments, cutoff merges, vertex limits, per-point limits and lattices")
}
