## fmesher's mesh generator on the sphere, called directly: fmesher:::fmesher_rcdt()
## with points on a sphere centred at the origin (caps of points, with and
## without refinement, points around the whole sphere, globe points, a boundary
## and interior segments), for the port in src/spde/fmesher (FmesherRCDT), as
## test/reference/R/fmesher_rcdt.R does in the plane. One case is on a sphere
## of radius 6371, where fmesher, which assumes the unit sphere in places,
## meshes the whole sphere around a cap of points.
##
## The cases marked `hangs` are inputs on which fmesher_rcdt never finishes
## (checked here with a timeout; with fmesher's fixed build, the default
## FMESHER_REFERENCE, those that its fixes 032-035 finish are meshes); the
## port stops with a RefinementError:
## globe points on a sphere of radius 0.5, where a point location walk cycles,
## a refinement point is inserted again and again, or a big triangle cannot be
## split; and a cap of points with interior segments on the unit sphere, where
## a refinement point is inserted again and again (the first case of the
## randomised development cases of seed 3).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261201)

rcdt_outputs <- function(r) {
    list(s = golden_matrix(r$s), tv = golden_matrix(r$tv), tt = golden_matrix(r$tt),
         tti = golden_matrix(r$tti), idx = golden_vec(r$idx),
         segm_bnd_idx = golden_matrix(r$segm.bnd.idx), segm_bnd_grp = golden_vec(r$segm.bnd.grp),
         segm_int_idx = golden_matrix(r$segm.int.idx), segm_int_grp = golden_vec(r$segm.int.grp),
         manifold = r$manifold)
}
rcdt_case <- function(name, loc, options = list(), boundary = NULL, interior = NULL, boundary_grp = NULL,
                      timeout = 0) {
    opts <- modifyList(list(cutoff = 1e-12, delaunay = TRUE), options)
    as_idx <- function(x) if (is.null(x)) NULL else matrix(as.integer(x), nrow = NROW(x))
    run <- function() fmesher:::fmesher_rcdt(options = opts, loc = loc, boundary = as_idx(boundary),
                                             interior = as_idx(interior),
                                             boundary_grp = if (is.null(boundary_grp)) NULL else as.integer(boundary_grp))
    inputs <- drop_null(list(loc = golden_matrix(loc), options = opts, boundary = golden_matrix(as_idx(boundary)),
                             interior = golden_matrix(as_idx(interior)), boundary_grp = boundary_grp))
    if (timeout > 0) {
        job <- parallel::mcparallel(run())
        r <- parallel::mccollect(job, wait = FALSE, timeout = timeout)
        if (is.null(r)) {
            tools::pskill(job$pid)
            parallel::mccollect(job, wait = FALSE)
            message(name, ": no result after ", timeout, " s")
            return(list(name = name, inputs = inputs, hangs = TRUE))
        }
        ## The fixed fmesher (032-035) finishes it.
        if (golden_fmesher == "official") stop(name, " was expected to hang")
        r <- r[[1]]
        if (inherits(r, "try-error")) stop(name, ": ", r)
    } else {
        r <- run()
    }
    message(name, ": ", nrow(r$s), " vertices, ", nrow(r$tv), " triangles, ", r$manifold)
    list(name = name, inputs = inputs, output = rcdt_outputs(r))
}
ring <- function(k, offset = 0L) cbind(offset + seq_len(k) - 1L, offset + c(seq_len(k - 1L), 0L))
lonlat <- function(lon, lat, R = 1) {
    lon <- lon * pi / 180
    lat <- lat * pi / 180
    R * cbind(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat))
}

cases <- list()
add <- function(x) cases[[length(cases) + 1L]] <<- x
cap <- lonlat(runif(30, -30, 30), runif(30, 20, 60))
add(rcdt_case("sphere_cap", cap))
add(rcdt_case("sphere_cap_cet16", cap, list(cet_sides = 16L, cet_margin = -0.05)))
add(rcdt_case("sphere_cap_refined", cap, list(cet_sides = 16L, rcdt_min_angle = 21, rcdt_max_edge = 0.1)))
u <- matrix(rnorm(150), ncol = 3)
u <- u / sqrt(rowSums(u^2))
add(rcdt_case("sphere_global", u, list(rcdt_min_angle = 21, rcdt_max_edge = 0.4)))
add(rcdt_case("sphere_globe_points", fmesher_globe_points(globe = 3), list(cet_sides = 16L, rcdt_max_edge = 0.5)))
bnd <- lonlat(c(-20, 20, 25, 0, -25), c(25, 25, 50, 62, 50))
inner <- lonlat(runif(15, -15, 15), runif(15, 30, 50))
add(rcdt_case("sphere_boundary", rbind(bnd, inner), list(rcdt_min_angle = 21, rcdt_max_edge = 0.08), boundary = ring(5)))
add(rcdt_case("sphere_interior", rbind(lonlat(c(-10, 0, 10), c(40, 45, 40)), cap),
              list(cet_sides = 16L, rcdt_min_angle = 21, rcdt_max_edge = 0.12), interior = cbind(0:1, 1:2)))
add(rcdt_case("sphere_radius", lonlat(runif(20, -30, 30), runif(20, 20, 60), R = 6371), list(rcdt_max_edge = 600)))

## Inputs on which fmesher_rcdt never finishes.
globe_half <- function(k) 0.5 * fmesher_globe_points(globe = k)
add(rcdt_case("sphere_hang_walk", globe_half(5), list(cutoff = 5e-13, cet_sides = 16L, cet_margin = -0.05,
                                                       rcdt_min_angle = 0, rcdt_max_edge = 0.5), timeout = 20))
add(rcdt_case("sphere_hang_steiner", globe_half(2), list(cutoff = 5e-4, cet_sides = 16L, cet_margin = -0.1,
                                                          rcdt_min_angle = 30, rcdt_max_edge = 0.05), timeout = 20))
add(rcdt_case("sphere_hang_big", globe_half(1), list(cutoff = 0.005, cet_sides = 16L, cet_margin = -0.05,
                                                      rcdt_min_angle = 30, rcdt_max_edge = 0.05, rcdt_max_n0 = 300L),
              timeout = 20))
## A cap of points with interior segments on the unit sphere: the generator of
## the randomised development cases, its first case for seed 3.
set.seed(3)
cap_lonlat <- function(n, lon0, lat0, r) {
    lat <- pmax(-89.9, pmin(89.9, lat0 + runif(n, -r, r)))
    lon <- lon0 + runif(n, -r, r) / pmax(cos(lat * pi / 180), 0.05)
    cbind(lon, lat)
}
kind <- sample(c("cap", "global", "boundary", "hole", "interior", "grid", "globe"), 1)
n <- sample(c(5, 20, 60, 200), 1)
R <- sample(c(1, 1, 1, 1, 6371, 0.5), 1)
lon0 <- runif(1, -180, 180)
lat0 <- runif(1, -70, 70)
r <- sample(c(1, 10, 30, 60), 1)
opts <- list(cutoff = sample(c(1e-12, 1e-3, 0.01), 1), delaunay = TRUE, cet_sides = sample(c(3L, 4L, 8L, 16L), 1),
             cet_margin = sample(c(-0.1, -0.05, 0.1), 1))
if (runif(1) < 0.8) {
    opts$rcdt_min_angle <- sample(c(0, 21, 25, 30), 1)
    opts$rcdt_max_edge <- sample(c(0.05, 0.1, 0.3, 1), 1)
}
if (runif(1) < 0.2) opts$rcdt_max_n0 <- as.integer(n + sample(c(10, 100), 1))
if (runif(1) < 0.2) opts$rcdt_max_n1 <- as.integer(n + sample(c(10, 100), 1))
ll <- cap_lonlat(n, lon0, lat0, r)
if (runif(1) < 0.3) ll <- round(ll, sample(0:2, 1))
loc <- lonlat(ll[, 1], ll[, 2])
k <- sample(2:6, 1)
lines <- cap_lonlat(2 * k, lon0, lat0, 0.8 * r)
loc <- rbind(lonlat(lines[, 1], lines[, 2]), loc)
stopifnot(kind == "interior", R == 1, nrow(loc) == 32)
add(rcdt_case("sphere_hang_steiner_unit", loc, opts, interior = cbind(2L * seq_len(k) - 2L, 2L * seq_len(k) - 1L),
              timeout = 20))

write_golden("fmesher_rcdt_sphere", inputs = list(cases = length(cases)), output = cases,
             description = "fmesher:::fmesher_rcdt() on the sphere, and inputs on which it never finishes")
