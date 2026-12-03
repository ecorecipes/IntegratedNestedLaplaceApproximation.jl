## Integration schemes (fmesher::fm_int) and log-Gaussian Cox processes
## (inlabru::lgcp):
##   fm_int_1d:      1-D meshes: full interval, intervals, points, cyclic, direct;
##   fm_int_2d:      a 2-D mesh: full domain and polygon samplers, stable and direct;
##   fm_int_product: a 2-D mesh crossed with a 1-D mesh, with blocks in both;
##   lgcp_1d:        1-D LGCP with a log-linear intensity;
##   lgcp_1d_spde:   1-D LGCP with a pcmatern field;
##   lgcp_2d:        2-D LGCP with a pcmatern field on a polygon sampler.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(inlabru)
    library(sf)
})

## The golden protocol of golden_inla(), passed through bru's options.
bru_golden_options <- list(
    num.threads = "1:1", safe = FALSE, bru_verbose = 0,
    control.inla = list(cmin = 0),
    control.compute = list(config = TRUE, internal.opt = FALSE, smtp = "taucs")
)

bru_extract <- function(fit) {
    out <- golden_extract(fit)
    out$bru <- list(
        inlabru = as.character(packageVersion("inlabru")),
        states = lapply(fit$bru_iinla$states, function(s) lapply(s, golden_vec)),
        n_inla = length(fit$bru_iinla$states)
    )
    out$marginals_random <- NULL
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

ips_1d <- function(ips, name = "x") {
    list(x = golden_vec(ips[[name]]), weight = golden_vec(ips$weight), block = golden_vec(ips$.block))
}

ips_2d <- function(ips) {
    xy <- st_coordinates(ips)
    out <- list(x = golden_vec(xy[, 1]), y = golden_vec(xy[, 2]), weight = golden_vec(ips$weight),
                block = golden_vec(ips$.block))
    if ("time" %in% names(ips)) out$time <- golden_vec(ips$time)
    out
}

## 1-D meshes.
m1 <- fm_mesh_1d(c(0, 1, 2.5, 3, 4))
mc <- fm_mesh_1d(c(0, 1, 2, 3), interval = c(0, 4), boundary = "cyclic")
case_1d <- function(name, mesh, samplers = NULL, int.args = NULL) {
    ips <- fm_int(mesh, samplers = samplers, int.args = int.args)
    c(list(name = name, knots = golden_vec(mesh$loc), interval = golden_vec(mesh$interval),
           cyclic = isTRUE(mesh$cyclic),
           sampler_type = if (is.null(samplers)) "none" else if (is.matrix(samplers)) "intervals" else "points",
           samplers = if (is.null(samplers)) NULL else if (is.matrix(samplers)) golden_matrix(samplers) else golden_vec(samplers),
           method = if (is.null(int.args$method)) "stable" else int.args$method,
           nsub = if (is.null(int.args$nsub1)) 30 else int.args$nsub1),
      ips_1d(ips))
}
cases <- list(
    case_1d("full", m1),
    case_1d("interval", m1, rbind(c(0.5, 3.5))),
    case_1d("two_intervals", m1, rbind(c(0.5, 1.7), c(2.2, 3.9))),
    case_1d("beyond", m1, rbind(c(-1, 0.6))),
    case_1d("points", m1, c(0.3, 2.7, 3.1)),
    case_1d("direct", m1, rbind(c(0.5, 3.5)), list(method = "direct", nsub1 = 3)),
    case_1d("cyclic_full", mc),
    case_1d("cyclic_wrap", mc, rbind(c(3.5, 4.5))),
    case_1d("cyclic_inside", mc, rbind(c(1.25, 2.5)))
)
write_golden("fm_int_1d", inputs = list(), output = list(cases = cases),
             description = "fmesher::fm_int on 1-D meshes: full interval, intervals, points, direct, cyclic")

## A 2-D mesh with polygon samplers (a non-convex pentagon and a square with a hole).
boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.25, 0.5), offset = c(0.1, 0.3))
ring1 <- rbind(c(0.1, 0.1), c(0.8, 0.2), c(0.55, 0.5), c(0.9, 0.9), c(0.2, 0.7), c(0.1, 0.1))
outer2 <- rbind(c(0, 0), c(1, 0), c(1, 1), c(0, 1), c(0, 0))
hole2 <- rbind(c(0.3, 0.3), c(0.3, 0.6), c(0.6, 0.6), c(0.6, 0.3), c(0.3, 0.3))
polys <- st_sf(geometry = st_sfc(st_polygon(list(ring1)), st_polygon(list(outer2, hole2))))
mesh_inputs <- list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                    ring1 = golden_matrix(ring1), outer2 = golden_matrix(outer2), hole2 = golden_matrix(hole2))
write_golden("fm_int_2d", inputs = mesh_inputs,
             output = list(
                 full = ips_2d(fm_int(list(geometry = mesh))),
                 c0 = golden_vec(Matrix::diag(fm_fem(mesh, order = 1)$c0)),
                 polygons = ips_2d(fm_int(list(geometry = mesh), samplers = polys)),
                 direct = ips_2d(fm_int(list(geometry = mesh), int.args = list(method = "direct", nsub2 = 2))),
                 polygons_direct = ips_2d(fm_int(list(geometry = mesh), samplers = polys,
                                                 int.args = list(method = "direct", nsub2 = 3)))),
             description = "fmesher::fm_int on a 2-D mesh: full domain, polygon samplers with a hole, direct")

## Space x time, with two polygon blocks and two time intervals.
tmesh <- fm_mesh_1d(0:3)
prod <- fm_int(list(geometry = mesh, time = tmesh),
               samplers = list(geometry = polys, time = rbind(c(0, 1.5), c(1.5, 3))))
write_golden("fm_int_product", inputs = c(mesh_inputs, list(tknots = golden_vec(tmesh$loc))),
             output = ips_2d(prod),
             description = "fmesher::fm_int over a 2-D mesh crossed with a 1-D mesh, blocks in both")

## 1-D LGCP: thinning of a dominating Poisson process on [0, 10].
set.seed(20261210)
lambda1 <- function(x) exp(1 + 0.25 * x - 0.03 * x^2)
cand <- runif(rpois(1, 10 * 5), 0, 10)
x <- round(sort(cand[runif(length(cand)) < lambda1(cand) / 5]), 3)
mesh1 <- fm_mesh_1d(seq(0, 10, by = 1))
fit <- lgcp(~ Intercept(1) + beta(x, model = "linear"), data = data.frame(x = x), formula = x ~ .,
            domain = list(x = mesh1), options = bru_golden_options)
write_golden("lgcp_1d", inputs = list(x = golden_vec(x), knots = golden_vec(mesh1$loc)),
             output = bru_extract(fit),
             description = "inlabru::lgcp on [0, 10]: log-linear intensity Intercept + beta * x")

spde1 <- inla.spde2.pcmatern(mesh1, prior.range = c(3, 0.5), prior.sigma = c(1, 0.5))
fit <- lgcp(~ Intercept(1) + field(x, model = spde1), data = data.frame(x = x), formula = x ~ .,
            domain = list(x = mesh1), samplers = list(x = rbind(c(0.5, 9.5))), options = bru_golden_options)
write_golden("lgcp_1d_spde", inputs = list(x = golden_vec(x), knots = golden_vec(mesh1$loc),
                                           samplers = golden_matrix(rbind(c(0.5, 9.5))),
                                           prior_range = c(3, 0.5), prior_sigma = c(1, 0.5)),
             output = bru_extract(fit),
             description = "inlabru::lgcp on [0, 10] with a pcmatern field, sampled on [0.5, 9.5]")

## 2-D LGCP on the pentagon.
set.seed(20261211)
lambda2 <- function(s) exp(5.5 + sin(3 * s[, 1]) * cos(2 * s[, 2]))
nc <- rpois(1, exp(6.5))
cand <- matrix(runif(2 * nc), nc, 2)
s <- round(cand[runif(nc) < lambda2(cand) / exp(6.5), , drop = FALSE], 3)
pts <- st_as_sf(data.frame(x = s[, 1], y = s[, 2]), coords = c("x", "y"))
inside <- lengths(st_within(pts, polys[1, ])) > 0
pts <- pts[inside, ]
s <- s[inside, , drop = FALSE]
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
fit <- lgcp(~ Intercept(1) + field(geometry, model = spde), data = pts, formula = geometry ~ .,
            domain = list(geometry = mesh), samplers = polys[1, ], options = bru_golden_options)
write_golden("lgcp_2d", inputs = c(mesh_inputs, list(sx = golden_vec(s[, 1]), sy = golden_vec(s[, 2]),
                                                     prior_range = c(0.5, 0.5), prior_sigma = c(1, 0.5))),
             output = bru_extract(fit),
             description = "inlabru::lgcp with a pcmatern field on a 2-D mesh, sampled in a non-convex pentagon")
