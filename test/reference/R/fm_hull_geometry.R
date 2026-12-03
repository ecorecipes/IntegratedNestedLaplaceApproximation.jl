## fmesher's non-convex hulls of polygons and lines (fm_nonconvex_hull,
## method "fm", format "fm"): the geometries' vertices with the points that
## divide their edges and, in polygons, a hexagon lattice. A polygon with a
## hole (given radii and the default), a multipolygon and the same polygons
## as two features, a line, a multiline, a line with concave = 0, and
## fm_extensions of the polygon with radii relative to its diameter.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})

golden_segm <- function(s) {
    list(loc = golden_matrix(s$loc[, 1:2, drop = FALSE]), idx = golden_matrix(s$idx), grp = golden_vec(s$grp),
         is_bnd = all(s$is.bnd))
}

outer <- rbind(c(0, 0), c(4, 0), c(4, 3), c(0, 3), c(0, 0))
hole <- rbind(c(1, 1), c(2, 1), c(2, 2), c(1, 2), c(1, 1))
square <- rbind(c(0, 0), c(1, 0), c(1, 1), c(0, 1), c(0, 0))
oblong <- rbind(c(2, 0), c(3, 0), c(3, 1.5), c(2, 1.5), c(2, 0))
t <- seq(0, 2 * pi, length.out = 30)
wave <- cbind(t, sin(t))
arc <- cbind(t[16:30], 2 + cos(t[16:30]))

poly <- st_sfc(st_polygon(list(outer, hole)))
multi <- st_sfc(st_multipolygon(list(list(square), list(oblong))))
features <- st_sfc(st_polygon(list(square)), st_polygon(list(oblong)))
line <- st_sfc(st_linestring(wave))
mline <- st_sfc(st_multilinestring(list(wave[1:15, ], arc)))

hull <- function(x, ...) golden_segm(fm_nonconvex_hull(x, ..., format = "fm"))
write_golden("fm_hull_geometry",
             inputs = list(outer = golden_matrix(outer), hole = golden_matrix(hole), square = golden_matrix(square),
                           oblong = golden_matrix(oblong), wave = golden_matrix(wave), arc = golden_matrix(arc)),
             output = list(
                 polygon = hull(poly, convex = 0.5),
                 polygon_default = hull(poly),
                 multipolygon = hull(multi, convex = 0.3),
                 features = hull(features, convex = 0.3),
                 line = hull(line, convex = 0.2),
                 multiline = hull(mline, convex = 0.25, concave = 0.4),
                 line_basic = hull(line, convex = 0.2, concave = 0),
                 extensions = lapply(fm_extensions(poly, convex = c(-0.1, -0.25), format = "fm"), golden_segm)),
             description = "fm_nonconvex_hull (method fm) and fm_extensions of polygons and lines")
