## fmesher's fm_delaunay_2d (R-INLA's inla.delaunay): grDevices' chull of the
## points, reversed, as the boundary of fm_rcdt_2d_inla with extend = list(n =
## 3) and no refinement. R's chull orders of point sets with collinear,
## duplicated, symmetric and nearly collinear hull points (whose floating-point
## line tests decide which points are vertices), of the degenerate sets, and
## the meshes. Deterministic.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261201)

golden_segm_idx <- function(s) list(idx = golden_matrix(s$idx), grp = golden_vec(s$grp))
golden_mesh <- function(m) list(loc = golden_matrix(m$loc[, 1:2]), tv = golden_matrix(m$graph$tv), n = m$n,
                                idx_loc = if (is.null(m$idx$loc)) NULL else golden_vec(m$idx$loc),
                                bnd = golden_segm_idx(m$segm$bnd), int = golden_segm_idx(m$segm$int))

## Points along lines y = a + b x, computed in floating point, with two points
## above them to close the hull: whether the points between the ends are hull
## vertices turns on rounding.
near_line <- function(a, b, n) {
    x <- sort(runif(n))
    rbind(cbind(x, a + b * x), c(0.3, a + b * 0.3 + 1), c(0.8, a + b * 0.8 + 1.5))
}
angles <- seq(0, 5) * pi / 3
sets <- list(
    random = matrix(runif(50), ncol = 2),
    grid = as.matrix(expand.grid(x = seq(0, 1, length.out = 5), y = seq(0, 0.6, length.out = 4))),
    duplicates = rbind(c(0, 0), c(1, 0), c(1, 1), c(0, 1), c(0, 0), c(0.5, 0.5), c(1, 1), c(0.3, 0.6)),
    hexagon = rbind(cbind(cos(angles), sin(angles)), c(0.1, 0.05)),
    tied_extremes = rbind(c(0, 0), c(0, 1), c(0, 0.5), c(2, 0), c(2, 1), c(2, 0.3), c(1, 1.5), c(1, -0.5)),
    near_line_1 = near_line(0.1, 1 / 3, 7),
    near_line_2 = near_line(-0.2, 0.7, 9),
    near_line_3 = near_line(0.05, 0.1, 12),
    near_line_4 = rbind(cbind(seq(0, 1, by = 0.1), 0.3 * seq(0, 1, by = 0.1)), c(0.5, 1))
)
degenerate <- list(
    vertical = cbind(rep(0.5, 5), c(0.3, 0.1, 0.9, 0.5, 0.2)),
    two = rbind(c(0, 0), c(1, 1)),
    one = matrix(c(0.2, 0.4), ncol = 2),
    same = rbind(c(0.2, 0.4), c(0.2, 0.4), c(0.2, 0.4)),
    horizontal = cbind(c(0.3, 0.1, 0.9, 0.5), rep(0.25, 4))
)
chulls <- lapply(c(sets, degenerate), function(p) list(points = golden_matrix(p), chull = grDevices::chull(p)))

meshes <- lapply(sets[c("random", "grid", "duplicates", "hexagon", "tied_extremes", "near_line_1", "near_line_4")],
                 function(p) {
                     m <- fm_delaunay_2d(p)
                     message(nrow(p), " points: ", m$n, " vertices, ", nrow(m$graph$tv), " triangles")
                     list(points = golden_matrix(p), mesh = golden_mesh(m))
                 })
inla_delaunay <- golden_mesh(suppressWarnings(INLA::inla.delaunay(sets$random)))

write_golden("delaunay",
             inputs = list(sets = lapply(c(sets, degenerate), golden_matrix)),
             output = list(chull = chulls, meshes = meshes, inla_delaunay = inla_delaunay),
             description = "grDevices' chull and fmesher's fm_delaunay_2d (R-INLA's inla.delaunay)")
