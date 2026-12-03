## inlabru's component inputs: layers and selectors of spatial covariates, and
## mappers for groups and replicates.
##   bru_layers:          Poisson counts with a raster covariate whose layer each
##                        point names (main_selector), and a covariate effect
##                        weighted by a raster layer (weights_layer);
##   bru_group_mapper:    an iid site effect over continuous time, its groups the
##                        nodes of a 1-D mesh (group_mapper = bm_fmesher), AR(1)
##                        between them;
##   bru_replicate_levels: an rw1 effect replicated over named regions;
##   bru_replicate_mapper: the same by region index, with an index mapper of an
##                        empty fourth replicate (replicate_mapper = bm_index).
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

## The raster of bru_extras.R (two layers, missing cells).
r <- rast(nrows = 4, ncols = 5, xmin = 0, xmax = 10, ymin = 0, ymax = 8, nlyrs = 2, names = c("elev", "temp"),
          crs = "")
set.seed(20270101)
elev <- round(rnorm(20), 4)
elev[c(3, 12)] <- NA
temp <- round(runif(20), 4)
temp[7] <- NA
values(r) <- cbind(elev, temp)
raster_inputs <- list(nrows = 4, ncols = 5, extent = c(0, 10, 0, 8), elev = golden_vec(elev),
                      temp = golden_vec(temp))

## Counts at points: a covariate from the layer each point names, and the
## effect of z weighted by the elevation.
set.seed(20270701)
d <- data.frame(x = round(runif(60, 0, 10), 3), y = round(runif(60, 0, 8), 3), z = round(rnorm(60), 3),
                which = sample(c("elev", "temp"), 60, replace = TRUE))
dsf <- st_as_sf(d, coords = c("x", "y"), remove = FALSE)
cov_sel <- bru_fill_missing(r, dsf, eval_spatial(r, dsf, layer = d$which), layer = d$which)
cov_e <- bru_fill_missing(r, dsf, eval_spatial(r, dsf, layer = "elev"), layer = "elev")
dsf$count <- rpois(60, exp(0.4 + 0.5 * cov_sel + 0.3 * cov_e * d$z))
fit <- bru(~ Intercept(1) + cov(r, main_selector = "which", model = "linear") +
               slope(z, weights = r, weights_layer = "elev", model = "linear"),
           bru_obs(count ~ ., family = "poisson", data = dsf), options = bru_golden_options)
write_golden("bru_layers",
             inputs = c(raster_inputs, list(x = golden_vec(d$x), y = golden_vec(d$y), z = golden_vec(d$z),
                                            which = d$which, count = golden_vec(dsf$count))),
             output = bru_extract(fit),
             description = "inlabru, a raster covariate by per-point layer (main_selector) and weights from a raster layer (weights_layer)")

## An iid site effect evolving in continuous time: groups at the nodes of a
## 1-D mesh, each observation between two of them; AR(1) between groups.
set.seed(20270702)
tmesh <- fm_mesh_1d(seq(0, 10, by = 2.5))
dg <- data.frame(site = sample(1:6, 80, replace = TRUE), t = round(runif(80, 0, 10), 3))
u <- matrix(rnorm(6 * 5, sd = 0.6), 6, 5)
A <- fm_basis(tmesh, dg$t)
dg$y <- round(1 + rowSums(as.matrix(A) * u[dg$site, ]) + rnorm(80, sd = 0.3), 4)
fit <- bru(~ Intercept(1) + field(site, model = "iid", group = t, group_mapper = bm_fmesher(tmesh),
                                  control.group = list(model = "ar1")),
           bru_obs(y ~ ., family = "gaussian", data = dg), options = bru_golden_options)
write_golden("bru_group_mapper",
             inputs = list(data = as.list(dg), knots = golden_vec(tmesh$loc)),
             output = bru_extract(fit),
             description = "inlabru, an iid effect grouped by a 1-D mesh mapper over time (group_mapper = bm_fmesher), AR(1) groups")

## An rw1 effect replicated over regions: named regions (inlabru's default
## mapper of character replicates), and integer indices with an index mapper
## of one more replicate than the data use (replicate_mapper = bm_index).
## inlabru 2.15.0.9007 stops with replicate_mapper = bm_factor(regions,
## factor_mapping = "full"): R-INLA gets the levels as replicate values.
set.seed(20270703)
regions <- c("south", "north", "east")
dr <- data.frame(t = rep(1:10, 6), region = rep(regions, each = 20))
dr$y <- round(1 + sin(dr$t / 2) * match(dr$region, regions) / 2 + rnorm(60, sd = 0.3), 4)
dr$index <- match(dr$region, regions)
fit <- bru(~ Intercept(1) + trend(t, model = "rw1", replicate = region),
           bru_obs(y ~ ., family = "gaussian", data = dr), options = bru_golden_options)
write_golden("bru_replicate_levels",
             inputs = list(data = as.list(dr)),
             output = bru_extract(fit),
             description = "inlabru, an rw1 effect replicated over named regions (the default mapper of character replicates)")
fit <- bru(~ Intercept(1) + trend(t, model = "rw1", replicate = index, replicate_mapper = bm_index(4)),
           bru_obs(y ~ ., family = "gaussian", data = dr), options = bru_golden_options)
write_golden("bru_replicate_mapper",
             inputs = list(data = as.list(dr), nrep = 4L),
             output = bru_extract(fit),
             description = "inlabru, an rw1 effect replicated by an index mapper with an empty fourth replicate (replicate_mapper = bm_index(4))")
