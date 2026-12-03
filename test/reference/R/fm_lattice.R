## fmesher's lattices, evaluators and pixel grids:
##   fm_lattice:   fm_lattice_2d (axes; longlat, longsinlat and mollweide
##                 units; a curvilinear grid) with its boundary segments,
##                 fm_mesh_2d_map both ways, and fm_lattice_Nd;
##   fm_evaluator: fm_evaluator and fm_evaluate on a planar mesh through a
##                 lattice (a lattice and points on its edges and vertices),
##                 on vignette 05's mesh and grid, on a sphere mesh through
##                 its three map projections, and on a 1-D mesh;
##   fm_pixels:    fm_pixels with mesh masks and polygon masks (fmexample's
##                 boundary, and a polygon with a hole whose edges pass
##                 through pixel centres).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})
set.seed(20261130)

golden_segm <- function(s) {
    list(loc = golden_matrix(s$loc), idx = golden_matrix(s$idx), grp = golden_vec(s$grp), is_bnd = all(s$is.bnd))
}
golden_lattice <- function(l) {
    list(x = golden_vec(l$x), y = golden_vec(l$y), dims = golden_vec(l$dims), loc = golden_matrix(l$loc),
         segm = golden_segm(l$segm))
}

## Lattices and map projections.
axes <- golden_lattice(fm_lattice_2d(seq(0, 1, length.out = 17), seq(-1, 2, length.out = 10)))
units <- lapply(c(longlat = "longlat", longsinlat = "longsinlat", mollweide = "mollweide"), function(u)
    golden_lattice(fm_lattice_2d(dims = c(13, 7), units = u)))
X <- outer(1:4, 1:3, function(i, j) i + 0.1 * j^2)
Y <- outer(1:4, 1:3, function(i, j) j - 0.05 * i)
curvilinear <- golden_lattice(fm_lattice_2d(X, Y))

lonlat <- rbind(cbind(runif(20, -180, 180), runif(20, -90, 90)),
                cbind(c(0, 90, -90, 180, -180, 45, 30), c(0, 0, 90, -90, 45, 60, -30)))
longsinlat <- cbind(lonlat[, 1], sin(lonlat[, 2] * pi / 180))
mollweide <- rbind(cbind(runif(20, -2, 2), runif(20, -1, 1)), c(0, 1), c(0, -1), c(2, 0), c(1.9, 0.9))
sphere <- matrix(rnorm(3 * 25), 25, 3)
sphere <- rbind(sphere / sqrt(rowSums(sphere^2)), c(0, 0, 1), c(0, 0, -1), c(1, 0, 0), c(0, -1, 0))
maps <- list(
    longlat = list(inverse = golden_matrix(fm_mesh_2d_map(lonlat, "longlat")),
                   forward = golden_matrix(fm_mesh_2d_map(sphere, "longlat", inverse = FALSE))),
    longsinlat = list(inverse = golden_matrix(fm_mesh_2d_map(longsinlat, "longsinlat")),
                      forward = golden_matrix(fm_mesh_2d_map(sphere, "longsinlat", inverse = FALSE))),
    mollweide = list(inverse = golden_matrix(fm_mesh_2d_map(mollweide, "mollweide")),
                     forward = golden_matrix(fm_mesh_2d_map(sphere, "mollweide", inverse = FALSE))))

golden_lattice_nd <- function(l) list(loc = golden_matrix(l$loc), dims = golden_vec(l$dims),
                                      values = lapply(l$values, golden_vec))
## fmesher's fixed build (009) refuses duplicated axis values: its error.
golden_or_error <- function(expr) tryCatch(expr, error = function(e) list(error = conditionMessage(e)))
nd <- list(list = golden_or_error(golden_lattice_nd(fm_lattice_Nd(list(c(3, 1, 2), c(0.5, 0), c(1, 1, 2))))),
           unit = golden_lattice_nd(fm_lattice_Nd(NULL, dims = c(3, 4))),
           bbox = golden_lattice_nd(fm_lattice_Nd(fm_bbox(rbind(c(-1, 0), c(2, 0.3))), dims = c(4, 5))))

write_golden("fm_lattice",
             inputs = list(X = golden_matrix(X), Y = golden_matrix(Y), lonlat = golden_matrix(lonlat),
                           longsinlat = golden_matrix(longsinlat), mollweide = golden_matrix(mollweide),
                           sphere = golden_matrix(sphere)),
             output = list(axes = axes, units = units, curvilinear = curvilinear, maps = maps, nd = nd),
             description = "fm_lattice_2d, fm_mesh_2d_map and fm_lattice_Nd")

## Evaluators.
## The points not located (`ok` false) as indices; the lattice's points only
## where a map projection computes them.
golden_evaluator <- function(e, field, A = TRUE, loc = FALSE) {
    drop_null(list(x = golden_vec(e$x), y = golden_vec(e$y),
                   loc = if (loc) golden_matrix(e$lattice$loc),
                   A = if (A) golden_sparse(e$proj$A), missed = which(!e$proj$ok),
                   values = golden_vec(fm_evaluate(e, field = field))))
}
grid <- as.matrix(expand.grid(0:4, 0:3))
planar <- fm_mesh_2d_inla(loc = grid, max.edge = 2, cutoff = 0)
field <- rnorm(planar$n)
points <- rbind(as.matrix(expand.grid(seq(-0.5, 4.5, by = 0.5), seq(-0.5, 3.5, by = 0.5))), c(0.3, 0.7))
fields <- cbind(field, rnorm(planar$n))
on_points <- fm_evaluator(planar, loc = points)

domain <- cbind(c(0, 1, 1, 0.7, 0), c(0, 0, 0.7, 1, 1))
toy <- fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.092, 0.2))
toy_field <- rnorm(toy$n)

globe <- fm_rcdt_2d_inla(globe = 3)
globe_field <- rnorm(globe$n)

line <- fm_mesh_1d(c(0, 0.3, 1, 2.2, 3), boundary = c("neumann", "free"), degree = 2)
line_field <- rnorm(fm_dof(line))

write_golden("fm_evaluator",
             inputs = list(planar = list(loc = golden_matrix(planar$loc), tv = golden_matrix(planar$graph$tv),
                                         field = golden_vec(field), fields = golden_matrix(fields),
                                         points = golden_matrix(points)),
                           toy = list(loc = golden_matrix(toy$loc), tv = golden_matrix(toy$graph$tv),
                                      field = golden_vec(toy_field)),
                           globe = list(loc = golden_matrix(globe$loc), tv = golden_matrix(globe$graph$tv),
                                        field = golden_vec(globe_field)),
                           line = list(loc = golden_vec(line$loc), field = golden_vec(line_field))),
             output = list(
                 planar = golden_evaluator(fm_evaluator(planar, dims = c(33, 29)), field),
                 planar_limits = golden_evaluator(fm_evaluator(planar, xlim = c(-1, 3), ylim = c(0.5, 4),
                                                               dims = c(17, 15)), field),
                 planar_points = list(A = golden_sparse(on_points$proj$A), missed = which(!on_points$proj$ok),
                                      values = golden_matrix(fm_evaluate(planar, field = fields, loc = points))),
                 toy = golden_evaluator(fm_evaluator(toy, xlim = c(0, 1), ylim = c(0, 1), dims = c(101, 101)),
                                        toy_field, A = FALSE),
                 globe = lapply(c(longlat = "longlat", longsinlat = "longsinlat", mollweide = "mollweide"),
                                function(p) golden_evaluator(fm_evaluator(globe, dims = c(17, 9), projection = p),
                                                             globe_field, loc = TRUE)),
                 line = golden_evaluator(fm_evaluator(line, dims = 23), line_field),
                 line_limits = golden_evaluator(fm_evaluator(line, xlim = c(-1, 4), dims = 11), line_field)),
             description = "fm_evaluator and fm_evaluate on planar, sphere and 1-D meshes")

## Pixel grids.
mesh <- fmexample$mesh
boundary <- fmexample$boundary_sf[[1]]
square <- st_sfc(st_polygon(list(rbind(c(-2, -2), c(1, -2), c(1, 2), c(-2, 2), c(-2, -2)),
                                 rbind(c(-1, -1), c(-1, 0.5), c(0, 0.5), c(0, -1), c(-1, -1)))))
rings <- function(p) {
    xy <- st_coordinates(p)
    lapply(split(seq_len(nrow(xy)), xy[, "L1"]), function(i) golden_matrix(unname(xy[i, c("X", "Y")])))
}
golden_pixels <- function(p) golden_matrix(unname(st_coordinates(p)))
write_golden("fm_pixels",
             inputs = list(loc = golden_matrix(mesh$loc), tv = golden_matrix(mesh$graph$tv),
                           boundary = rings(boundary), square = rings(square)),
             output = list(
                 mesh = golden_pixels(fm_pixels(mesh, dims = c(40, 30))),
                 none = golden_pixels(fm_pixels(mesh, dims = c(12, 9), mask = FALSE)),
                 boundary = golden_pixels(fm_pixels(mesh, dims = c(25, 35), mask = boundary)),
                 boundary_full = golden_pixels(fm_pixels(mesh, dims = c(25, 35), mask = boundary, minimal = FALSE)),
                 square = golden_pixels(fm_pixels(mesh, dims = c(31, 31), xlim = c(-3, 3), ylim = c(-3, 3),
                                                  mask = square))),
             description = "fm_pixels with mesh and polygon masks")
