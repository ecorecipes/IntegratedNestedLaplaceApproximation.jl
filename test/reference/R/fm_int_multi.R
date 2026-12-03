## Samplers over several domains (fmesher's fm_int_multi_sampler):
##   fm_int_multi: a table whose rows each sample a polygon or a line in
##                 space and an interval or a point in time, integrated
##                 blockwise, with sampler weights and an extra column copied
##                 to the points; combined with a named single-domain sampler
##                 or a domain integrated whole (fm_int.list);
##   lgcp_multi:   inlabru::lgcp in space and time, points observed in three
##                 polygons over different time windows (sampler weights, and
##                 an extra column the points lack).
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

## Vertex-projected points are XYZ; read x and y from each point.
ips_frame <- function(ips) {
    g <- st_geometry(ips)
    xy <- t(vapply(seq_along(g), function(i) as.numeric(unclass(g[[i]]))[1:2], numeric(2)))
    out <- list(x = golden_vec(xy[, 1]), y = golden_vec(xy[, 2]), weight = golden_vec(ips$weight),
                block = golden_vec(ips$.block))
    for (nm in c("time", "g", "effort")) if (nm %in% names(ips)) out[[nm]] <- golden_vec(ips[[nm]])
    out
}

boundary <- matrix(c(0, 0, 10, 0, 10, 10, 0, 10), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(2, 4), offset = c(0.5, 2))
tmesh <- fm_mesh_1d(seq(0, 4, by = 1))
square1 <- rbind(c(2, 2), c(6, 2), c(6, 6), c(2, 6), c(2, 2))
square2 <- rbind(c(5, 5), c(9, 5), c(9, 9), c(5, 9), c(5, 5))
line <- cbind(c(1.2, 4.7, 8.6), c(7.1, 7.6, 7.3))
intervals <- rbind(c(0, 2), c(1.5, 4), c(0.5, 3.25))

samplers <- st_sf(effort = c(1, 0.5, 2), weight = c(2, 1, 0.5),
                  geometry = st_sfc(st_polygon(list(square1)), st_polygon(list(square2)), st_linestring(line)))
samplers$time <- intervals
at_times <- samplers
at_times$time <- c(0.5, 2.25, 3)
domain <- list(geometry = mesh, time = tmesh)
domain3 <- list(geometry = mesh, time = tmesh, g = c(1, 2, 3))

write_golden("fm_int_multi",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                           time_knots = golden_vec(tmesh$loc), square1 = golden_matrix(square1),
                           square2 = golden_matrix(square2), line = golden_matrix(line),
                           intervals = golden_matrix(intervals), times = golden_vec(at_times$time),
                           effort = golden_vec(samplers$effort), weight = golden_vec(samplers$weight),
                           columns = names(samplers)),
             output = list(
                 intervals = ips_frame(fm_int(domain, samplers = samplers)),
                 points = ips_frame(fm_int(domain, samplers = at_times)),
                 whole = ips_frame(fm_int(domain3, samplers = samplers)),
                 named = ips_frame(fm_int(domain3, samplers = list(g = c(3, 1), samplers)))),
             description = "fmesher::fm_int with samplers over several domains (space and time), blockwise")

## Points in three squares, each observed over its own time window, at
## intensity exp(1 + 0.3 t) per unit area and time (thinned by the weights).
square3 <- rbind(c(1, 6), c(4, 6), c(4, 9), c(1, 9), c(1, 6))
windows <- rbind(c(0, 2), c(1.5, 4), c(0.5, 3.25))
survey <- st_sf(effort = c(1, 0.5, 2), weight = c(1, 0.6, 0.8),
                geometry = st_sfc(st_polygon(list(square1)), st_polygon(list(square2)), st_polygon(list(square3))))
survey$time <- windows
set.seed(20270603)
pts <- do.call(rbind, lapply(1:3, function(k) {
    box <- st_bbox(survey$geometry[k])
    t <- seq(windows[k, 1], windows[k, 2], length.out = 200)
    rate <- 16 * survey$weight[k] * mean(exp(1 + 0.3 * t)) * diff(windows[k, ])
    n <- rpois(1, rate)
    tt <- runif(10 * n + 10, windows[k, 1], windows[k, 2])
    keep <- runif(length(tt)) < exp(0.3 * (tt - windows[k, 2]))
    tt <- head(tt[keep], n)
    data.frame(x = round(runif(length(tt), box["xmin"], box["xmax"]), 4),
               y = round(runif(length(tt), box["ymin"], box["ymax"]), 4), time = round(tt, 4))
}))
pts_sf <- st_as_sf(pts, coords = c("x", "y"), remove = FALSE)
fit <- lgcp(~ Intercept(1) + beta_t(time, model = "linear"), data = pts_sf, samplers = survey,
            domain = list(geometry = mesh, time = tmesh), formula = geometry + time ~ .,
            options = bru_golden_options)
write_golden("lgcp_multi",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                           time_knots = golden_vec(tmesh$loc), square1 = golden_matrix(square1),
                           square2 = golden_matrix(square2), square3 = golden_matrix(square3),
                           windows = golden_matrix(windows), effort = golden_vec(survey$effort),
                           weight = golden_vec(survey$weight), x = golden_vec(pts$x), y = golden_vec(pts$y),
                           time = golden_vec(pts$time)),
             output = bru_extract(fit),
             description = "inlabru::lgcp in space and time with samplers over both domains (fm_int_multi_sampler)")
