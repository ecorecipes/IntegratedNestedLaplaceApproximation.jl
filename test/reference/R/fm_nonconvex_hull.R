## fmesher's domain boundaries:
##   fm_contour:  grDevices::contourLines (which fm_nonconvex_hull calls) on
##                a smooth field, a distance field, a field with saddles and
##                values on the levels, and one with missing values;
##   fm_hull:     fm_nonconvex_hull (method "fm", format "fm") on several
##                point sets and options, including concave = 0, and
##                fm_extensions;
##   fm_segm_ops: fm_simplify_helper, fm_simplify (boundary and interior),
##                fm_segm_join, fm_segm_split and fm_as_segm of a polygon
##                with a hole.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})
set.seed(20261201)

golden_segm <- function(s) {
    list(loc = golden_matrix(s$loc[, 1:2, drop = FALSE]), idx = golden_matrix(s$idx), grp = golden_vec(s$grp),
         is_bnd = all(s$is.bnd))
}

## Contour lines.
contour_case <- function(x, y, z, levels) {
    lines <- contourLines(x, y, z, levels = levels)
    list(x = golden_vec(x), y = golden_vec(y), z = golden_matrix(z), levels = golden_vec(levels),
         lines = lapply(lines, function(l) list(level = l$level, x = golden_vec(l$x), y = golden_vec(l$y))))
}
x <- seq(0, 1, length.out = 23)
y <- seq(-1, 2, length.out = 17)
smooth <- outer(x, y, function(a, b) sin(5 * a) * cos(3 * b) + 0.3 * a * b) + matrix(rnorm(23 * 17) * 0.05, 23, 17)
pts <- matrix(runif(20), 10, 2)
gx <- seq(-0.3, 1.3, length.out = 31)
gy <- seq(-0.2, 1.2, length.out = 29)
distance <- matrix(splancs::nndistF(pts, as.matrix(expand.grid(gx, gy))), 31, 29)
saddle <- outer(0:6, 0:5, function(a, b) (a - 3)^2 - (b - 2.5)^2)
missing <- smooth
missing[5:7, 6:8] <- NA
write_golden("fm_contour",
             inputs = list(),
             output = list(smooth = contour_case(x, y, smooth, c(-0.5, 0, 0.25, 0.6)),
                           distance = contour_case(gx, gy, distance, c(0.1, 0.2)),
                           saddle = contour_case(0:6, 0:5, saddle, c(0, 2, -2.25)),
                           missing = contour_case(x, y, missing, c(0, 0.25))),
             description = "grDevices::contourLines on four fields")

## Non-convex hulls.
clusters <- rbind(matrix(runif(30), 15, 2), matrix(runif(20) * 0.4 + 1.6, 10, 2))
uniform <- matrix(runif(80) * c(3, 1), 40, 2)
theta <- runif(200) * 2 * pi
radius <- 1 + runif(200) * 0.3
annulus <- cbind(radius * cos(theta), radius * sin(theta))
hull <- function(x, ...) golden_segm(fm_nonconvex_hull(x, ..., format = "fm"))
write_golden("fm_hull",
             inputs = list(clusters = golden_matrix(clusters), uniform = golden_matrix(uniform),
                           annulus = golden_matrix(annulus)),
             output = list(
                 clusters = hull(clusters, convex = 0.2),
                 uniform = hull(uniform),
                 uniform_options = hull(uniform, convex = 0.1, concave = 0.4, resolution = c(50, 30), eps_rel = 0.05),
                 uniform_eps = hull(uniform, convex = 0.15, eps = 0.01),
                 annulus = hull(annulus, convex = 0.15, concave = 0.2),
                 basic = hull(clusters, convex = 0.2, concave = 0),
                 extensions = lapply(fm_extensions(clusters, convex = c(0.2, 0.5), format = "fm"), golden_segm),
                 extensions_default = lapply(fm_extensions(uniform, convex = c(-0.05, -0.2), format = "fm"),
                                             golden_segm)),
             description = "fm_nonconvex_hull (method fm) and fm_extensions")

## Segment operations.
t <- seq(0, 2 * pi, length.out = 200)
circle_loc <- cbind(cos(t), sin(t))
wave_loc <- cbind(t, sin(t * 4))
circle <- fm_segm(circle_loc, idx = seq_along(t), is.bnd = TRUE)
wave <- fm_segm(wave_loc, idx = seq_along(t), is.bnd = FALSE, grp = 3L)
a <- fm_segm(rbind(c(0, 0), c(1, 0), c(1, 1)), is.bnd = TRUE, grp = 2L)
b <- fm_segm(rbind(c(2, 0), c(3, 0), c(3, 1), c(2, 1)), is.bnd = TRUE)
poly <- st_sfc(st_polygon(list(rbind(c(0, 0), c(4, 0), c(4, 3), c(0, 3), c(0, 0)),
                               rbind(c(1, 1), c(2, 1), c(2, 2), c(1, 2), c(1, 1)))))
joined <- fm_segm_join(list(a, b))
write_golden("fm_segm_ops",
             inputs = list(circle = golden_matrix(circle_loc), wave = golden_matrix(wave_loc)),
             output = list(
                 helper = fm_simplify_helper(circle_loc, seq_along(t), eps = 0.01),
                 helper_rel = fm_simplify_helper(wave_loc, seq_along(t), eps_rel = 0.1),
                 circle = golden_segm(fm_simplify(circle, eps_rel = 0.1)),
                 wave = golden_segm(fm_simplify(wave, eps = 0.05)),
                 joined = golden_segm(joined),
                 joined_grp = golden_segm(fm_segm_join(list(a, b), grp = c(5L, 6L))),
                 split = lapply(fm_segm_split(joined), golden_segm),
                 polygon = golden_segm(fm_as_segm(poly))),
             description = "fm_simplify_helper, fm_simplify, fm_segm_join, fm_segm_split, fm_as_segm")
