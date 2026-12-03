## inlabru's experimental tools: spatial cross-validation partitions and
## hierarchical mesh bases.
##   bru_cv_partition:       cv_partition (a chessboard of 2 x 3 cells, of
##                           cells of a resolution, one with a hull option, and
##                           of terra's default grid; without colours, 3 x 4
##                           cells, a resolution, and a resolution with nrows,
##                           which takes precedence: the inlabru fork's fix 019)
##                           and cv_hex (two cell sizes) of two samplers (a
##                           polygon with a notch and a hole, and a triangle):
##                           the hull's extent, the grid's cells or hexagons
##                           (with their colours or groups), and the pieces'
##                           rings and areas;
##   bru_hierarchical_basis: make_hierarchical_mesh_basis on a 2-D mesh (each
##                           method, alpha 1, 1.5, 2 and NULL for the Laplace
##                           ones, forward and backward), on a 1-D mesh and on
##                           a mesh of two parts;
##   bru_pcmatern_B:         a Gaussian bru fit of an inla.spde2.pcmatern_B
##                           field in the default hierarchical basis of a 2-D
##                           mesh (one INLA run), with the model's matrices.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(inlabru)
    library(sf)
    library(terra)
})

## The golden protocol of golden_inla(), passed through bru's options.
bru_golden_options <- list(
    num.threads = "1:1", safe = FALSE, bru_verbose = 0,
    control.inla = list(cmin = 0),
    control.compute = list(config = TRUE, internal.opt = FALSE, smtp = "taucs")
)

bru_extract <- function(fit) {
    out <- golden_extract(fit)
    out$bru <- list(inlabru = as.character(packageVersion("inlabru")),
                    states = lapply(fit$bru_iinla$states, function(s) lapply(s, golden_vec)),
                    n_inla = length(fit$bru_iinla$states))
    cf <- out$configs
    cf$config <- lapply(cf$config, function(c) {
        c$Predictor <- NULL
        c$APredictor <- NULL
        c$Qinv <- NULL
        c$Q <- c$Qprior <- c$ll_info <- NULL
        c
    })
    out$configs <- cf
    out
}

## ---------------------------------------------------------------------------
## Cross-validation partitions.

## A piece's rings (closed, as sf gives them), polygon by polygon.
piece_rings <- function(g) {
    s <- sf::st_sfc(g)
    if (inherits(g, "GEOMETRYCOLLECTION")) s <- sf::st_collection_extract(s, "POLYGON")
    rings <- list()
    for (k in seq_along(s)) {
        m <- s[[k]]
        polygons <- if (inherits(m, "MULTIPOLYGON")) unclass(m) else list(unclass(m))
        for (p in polygons) for (r in p) rings[[length(rings) + 1]] <- golden_matrix(r)
    }
    rings
}
pieces <- function(x) {
    geoms <- sf::st_geometry(x)
    list(type = as.character(sf::st_geometry_type(geoms)), area = as.numeric(sf::st_area(geoms)),
         rings = lapply(seq_along(geoms), function(i) piece_rings(geoms[[i]])))
}
first_ring <- function(p) golden_matrix(unclass(p)[[1]])

ring <- rbind(c(0, 0), c(4, 0), c(4, 3), c(2, 1.5), c(0, 3), c(0, 0))
hole <- rbind(c(0.5, 0.4), c(1.6, 0.6), c(1.4, 1.1), c(0.6, 0.9), c(0.5, 0.4))
triangle <- rbind(c(5, 0.5), c(6.1, 0.5), c(5.9, 2.2), c(5, 0.5))
smp <- st_sf(geometry = st_sfc(st_polygon(list(ring, hole)), st_polygon(list(triangle))))

## inlabru's grid (cv_partition's, with the inlabru fork's fix 019: terra is
## given only the grid arguments given, so that its defaults, 10 rows and 10
## columns, apply to the others, and resolution takes precedence).
partition_grid <- function(resolution = NULL, nrows = NULL, ncols = NULL, ...) {
    args <- list(terra::ext(sf::st_as_sf(fm_nonconvex_hull(smp, ...))), crs = fm_crs(smp)$input)
    args$nrows <- nrows
    args$ncols <- ncols
    args$resolution <- resolution
    do.call(terra::rast, args)
}
partition_case <- function(args) {
    chess <- if (is.null(args$chess)) TRUE else args$chess
    grid <- do.call(partition_grid, args[setdiff(names(args), "chess")])
    out <- list(args = args, extent = as.vector(terra::ext(grid)), dim = dim(grid)[1:2])
    result <- suppressWarnings(do.call(cv_partition, c(list(smp), args)))
    if (chess) {
        cast <- suppressWarnings(sf::st_cast(sf::st_as_sf(terra::as.polygons(terra::init(grid, "chess"))), "POLYGON"))
        out$cells <- lapply(sf::st_geometry(cast), first_ring)
        out$colours <- cast$chess
        out$white <- c(list(chess = result$white$chess), pieces(result$white))
        out$black <- c(list(chess = result$black$chess), pieces(result$black))
    } else {
        out$cells <- lapply(sf::st_geometry(sf::st_as_sf(terra::as.polygons(grid))), first_ring)
        out$pieces <- pieces(result)
    }
    out
}
hex_case <- function(cellsize, n_group) {
    bnd <- fm_nonconvex_hull(smp, convex = -0.01)
    b <- sf::st_bbox(bnd)
    hexagons <- sf::st_make_grid(bnd, cellsize = cellsize, square = FALSE)
    ## inlabru's groups of the hexagons, by their centroids' columns.
    x <- sf::st_coordinates(sf::st_centroid(sf::st_sf(geometry = hexagons)))[, 1]
    groups <- ((match(round(x, 8), sort(unique(round(x, 8)))) - 1) %% n_group) + 1
    result <- suppressWarnings(cv_hex(smp, cellsize = cellsize, n_group = n_group))
    list(cellsize = cellsize, n_group = n_group, extent = unname(c(b["xmin"], b["xmax"], b["ymin"], b["ymax"])),
         hexagons = lapply(hexagons, first_ring), groups = groups,
         pieces = c(list(group = result$group), pieces(result)))
}

partitions <- list(
    chess_2x3 = partition_case(list(nrows = 2, ncols = 3)),
    chess_resolution = partition_case(list(resolution = 0.7)),
    chess_resolution_xy = partition_case(list(resolution = c(0.45, 0.6), convex = -0.05)),
    chess_default_grid = partition_case(list(chess = TRUE)),
    plain_3x4 = partition_case(list(nrows = 3, ncols = 4, chess = FALSE)),
    plain_resolution = partition_case(list(resolution = 0.9, chess = FALSE)),
    plain_resolution_nrows = partition_case(list(resolution = 0.9, nrows = 2, chess = FALSE))
)
hexes <- list(hex_1.5 = hex_case(1.5, 2), hex_0.6 = hex_case(0.6, 3))
write_golden("bru_cv_partition",
             inputs = list(samplers = list(list(golden_matrix(ring), golden_matrix(hole)), list(golden_matrix(triangle))),
                           sf = as.character(packageVersion("sf")), terra = as.character(packageVersion("terra"))),
             output = list(partitions = partitions, hex = hexes),
             description = "inlabru::cv_partition and cv_hex of two polygons: extents, cells, hexagons, pieces")

## ---------------------------------------------------------------------------
## Hierarchical mesh bases.

boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.3, 0.6), offset = c(0.1, 0.3))
mesh1 <- fm_mesh_1d(c(0, 0.5, 1.5, 2, 3.5, 4, 6))
two_loc <- rbind(c(0, 0), c(1, 0), c(0, 1), c(1, 1), c(3, 0), c(4, 0), c(3.5, 1))
two <- fm_rcdt_2d_inla(loc = two_loc, tv = rbind(c(1, 2, 4), c(1, 4, 3), c(5, 6, 7)))
basis <- function(m, ...) {
    args <- list(...)
    c(lapply(args, function(a) if (is.null(a)) "NULL" else a),
      list(B = golden_sparse(make_hierarchical_mesh_basis(m, ...))))
}
bases <- list(default = basis(mesh), backward = basis(mesh, forward = FALSE))
for (method in c("laplace", "laplace2", "graphlaplace", "graphlaplace2")) {
    for (alpha in list(1, 1.5, 2, NULL)) {
        name <- paste0(method, "_", if (is.null(alpha)) "NULL" else alpha)
        bases[[name]] <- basis(mesh, method = method, alpha = alpha)
    }
}
bases$laplace_backward <- basis(mesh, method = "laplace", alpha = 1.5, forward = FALSE)
write_golden("bru_hierarchical_basis",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                           knots = as.vector(mesh1$loc), two_loc = golden_matrix(two_loc),
                           two_tv = golden_matrix(two$graph$tv)),
             output = list(mesh = bases,
                           mesh1 = list(default = basis(mesh1), laplace = basis(mesh1, method = "laplace")),
                           two = list(default = basis(two), backward = basis(two, forward = FALSE))),
             description = "inlabru::make_hierarchical_mesh_basis on 2-D meshes (one of two parts) and a 1-D mesh")

## ---------------------------------------------------------------------------
## A pcmatern field in a hierarchical basis.

set.seed(20271201)
n <- 100
d <- data.frame(sx = round(runif(n), 3), sy = round(runif(n), 3))
d$y <- round(1 + sin(6 * d$sx) * cos(5 * d$sy) + rnorm(n, sd = 0.2), 4)
B <- make_hierarchical_mesh_basis(mesh)
spde <- inla.spde2.pcmatern_B(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5), B = B)
fit <- bru(~ Intercept(1) + field(cbind(sx, sy), model = spde), bru_obs(y ~ ., family = "gaussian", data = d),
           options = bru_golden_options)
write_golden("bru_pcmatern_B",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv), data = as.list(d),
                           prior_range = c(0.5, 0.5), prior_sigma = c(1, 0.5)),
             output = c(bru_extract(fit),
                        list(B = golden_sparse(B), M0 = golden_sparse(spde$param.inla$M0),
                             M1 = golden_sparse(spde$param.inla$M1), M2 = golden_sparse(spde$param.inla$M2))),
             description = "inlabru: a Gaussian bru fit of inla.spde2.pcmatern_B in make_hierarchical_mesh_basis's basis")
