## Line samplers (transects) and distance sampling:
##   fm_int_lines:      fmesher::fm_int on a 2-D mesh with line samplers
##                      (LINESTRING and MULTILINESTRING features, a segment
##                      with an end outside the mesh, sampler weights), direct
##                      and stable, and crossed with a 1-D distance mesh;
##   lgcp_distance:     inlabru::lgcp distance-sampling model: detections along
##                      transects with a half-normal detection function.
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

ips_2d <- function(ips) {
    xy <- st_coordinates(ips)
    out <- list(x = golden_vec(xy[, 1]), y = golden_vec(xy[, 2]), weight = golden_vec(ips$weight),
                block = golden_vec(ips$.block))
    if ("distance" %in% names(ips)) out$distance <- golden_vec(ips$distance)
    out
}

boundary <- matrix(c(0, 0, 10, 0, 10, 10, 0, 10), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(1.2, 3), offset = c(0.5, 2))

## Transects: four three-vertex lines, a two-part line, and a line whose
## first segment starts outside the mesh (so fmesher drops that segment).
set.seed(20270301)
lines <- lapply(1:4, function(k) {
    x <- round(c(1.2, 4.7, 8.6) + runif(3, -0.2, 0.2), 4)
    y <- round(1 + 2 * k + c(0, runif(2, -0.5, 0.5)), 4)
    cbind(x, y)
})
part1 <- round(cbind(c(2.1, 3.9), c(1.15, 1.6)), 4)
part2 <- round(cbind(c(5.3, 7.85, 8.2), c(1.4, 0.95, 1.7)), 4)
outside <- round(cbind(c(-3.3, 0.6, 2.45), c(9.2, 9.35, 8.8)), 4)
geometry <- st_sfc(c(lapply(lines, st_linestring), list(st_multilinestring(list(part1, part2)),
                                                       st_linestring(outside))))
samplers <- st_sf(weight = c(1, 2, 0.5, 1, 1.5, 1), geometry = geometry)
dmesh <- fm_mesh_1d(seq(0, 1, by = 0.25))
write_golden("fm_int_lines",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                           lines = lapply(lines, golden_matrix), part1 = golden_matrix(part1),
                           part2 = golden_matrix(part2), outside = golden_matrix(outside),
                           weight = golden_vec(samplers$weight), distance_knots = golden_vec(dmesh$loc)),
             output = list(
                 direct = ips_2d(fm_int(mesh, samplers = samplers, int.args = list(method = "direct"))),
                 stable = ips_2d(fm_int(mesh, samplers = samplers)),
                 unweighted = ips_2d(fm_int(mesh, samplers = geometry)),
                 product = ips_2d(fm_int(list(geometry = mesh, distance = dmesh), samplers = samplers))),
             description = "fmesher::fm_int with line samplers on a 2-D mesh: direct, stable, weights, and crossed with a distance mesh")

## Distance sampling: animals at intensity exp(Intercept) on the plane are
## detected from both sides of the transects with probability
## exp(-distance^2 / (2 sigma^2)), sigma = exp(lsig), up to distance 1.
set.seed(20270302)
transects <- st_sf(geometry = st_sfc(lapply(lines, st_linestring)))
seg <- do.call(rbind, lapply(lines, function(l) cbind(l[-nrow(l), , drop = FALSE], l[-1, , drop = FALSE])))
len <- sqrt((seg[, 3] - seg[, 1])^2 + (seg[, 4] - seg[, 2])^2)
n <- rpois(1, 2 * sum(len) * exp(3.2))
k <- sample(seq_along(len), n, replace = TRUE, prob = len)
u <- runif(n)
d <- runif(n)
keep <- runif(n) < exp(-d^2 / (2 * 0.35^2))
k <- k[keep]; u <- u[keep]; d <- round(d[keep], 4)
side <- sample(c(-1, 1), length(k), replace = TRUE)
dx <- seg[k, 3] - seg[k, 1]; dy <- seg[k, 4] - seg[k, 2]
nx <- -dy / len[k]; ny <- dx / len[k]
dets <- data.frame(x = round(seg[k, 1] + u * dx + side * d * nx, 4), y = round(seg[k, 2] + u * dy + side * d * ny, 4),
                   distance = d)
dets_sf <- st_as_sf(dets, coords = c("x", "y"), remove = FALSE)
dmesh2 <- fm_mesh_1d(seq(0, 1, length.out = 11))
fit <- lgcp(~ Intercept(1) + lsig(1),
            data = dets_sf, samplers = transects, domain = list(geometry = mesh, distance = dmesh2),
            formula = geometry + distance ~ Intercept - 0.5 * (distance / exp(lsig))^2 + log(2),
            options = bru_golden_options)
write_golden("lgcp_distance",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                           lines = lapply(lines, golden_matrix), x = golden_vec(dets$x), y = golden_vec(dets$y),
                           distance = golden_vec(dets$distance), distance_knots = golden_vec(dmesh2$loc),
                           formula = "geometry + distance ~ Intercept - 0.5 * (distance / exp(lsig))^2 + log(2)"),
             output = bru_extract(fit),
             description = "inlabru::lgcp distance sampling along transects: half-normal detection, both sides")
