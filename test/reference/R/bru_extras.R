## inlabru extras: spatial covariates, logit aggregations, weights with a
## marginal transform, and the compressed Poisson-process likelihood.
##   spatial_covariates:   a terra raster and sf polygons evaluated at points
##                         (eval_spatial), boundary cases included, with
##                         nearest-cell infill (bru_fill_missing);
##   bru_spatial:          Poisson counts with raster covariates (layer named by
##                         the label and by main_layer; missing cells filled);
##   bru_logitaverage:     binomial block counts, pixel probabilities averaged;
##   bru_logitsum_log:     Poisson block counts with mean sum(w plogis(eta));
##   bru_logitsum_identity: Gaussian block values sum(w plogis(eta));
##   bru_weights_marginal: iid effects with an Exponential(1) marginal, scaled
##                         by weights;
##   lgcp_1d_compressed:   lgcp_1d with bru_compress_cp = TRUE, unweighted and
##                         with point weights.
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

## A 4 x 5 raster on [0, 10] x [0, 8] with two layers and missing cells.
## Values are in terra's cell order: by row from the top, left to right.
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

## Points: random ones, then the extent's edges and corners, cell boundaries,
## and points outside the extent.
set.seed(20270102)
px <- c(round(runif(12, 0, 10), 3), 0, 10, 2, 4.5, 7.25, 3.3, 6, 10, 0, -1, 11, 4.6, 5.3)
py <- c(round(runif(12, 0, 8), 3), 3.1, 5.7, 1.3, 0, 8, 6, 2, 0, 8, 3.4, 5.2, -0.5, 9.2)
pts <- st_as_sf(data.frame(x = px, y = py), coords = c("x", "y"))
selector <- rep(c("elev", "temp"), length.out = length(px))
ev_elev <- eval_spatial(r, pts, layer = "elev")
ev_temp <- eval_spatial(r, pts, layer = "temp")

## Polygons: two overlapping squares and a triangle, with a numeric and a
## character layer. Points inside, in the overlap, outside, and on edges and
## vertices (sf::st_intersects counts the boundary).
sq <- function(x0, x1, y0, y1) rbind(c(x0, y0), c(x1, y0), c(x1, y1), c(x0, y1), c(x0, y0))
tri <- rbind(c(6, 6), c(10, 6), c(8, 8), c(6, 6))
polys <- st_sf(val = c(1.5, -2, 0.25), region = c("a", "b", "c"),
               geometry = st_sfc(st_polygon(list(sq(0, 4, 0, 4))), st_polygon(list(sq(3, 8, 2, 6))),
                                 st_polygon(list(tri))))
qx <- c(1, 3.5, 6, 9, 4, 8, 3, 8, 6, 2, 8, 9.5)
qy <- c(1, 3, 4, 1, 1, 4, 2, 6, 6, 7, 7.5, 6.5)
qpts <- st_as_sf(data.frame(x = qx, y = qy), coords = c("x", "y"))

write_golden("spatial_covariates",
             inputs = c(raster_inputs,
                        list(px = golden_vec(px), py = golden_vec(py), selector = selector,
                             square1 = golden_matrix(sq(0, 4, 0, 4)), square2 = golden_matrix(sq(3, 8, 2, 6)),
                             triangle = golden_matrix(tri), val = golden_vec(polys$val), region = polys$region,
                             qx = golden_vec(qx), qy = golden_vec(qy))),
             output = list(
                 elev = golden_vec(ev_elev),
                 temp = golden_vec(ev_temp),
                 selected = golden_vec(eval_spatial(r, pts, layer = selector)),
                 elev_filled = golden_vec(bru_fill_missing(r, pts, ev_elev, layer = "elev")),
                 temp_filled = golden_vec(bru_fill_missing(r, pts, ev_temp, layer = "temp")),
                 polygon_val = golden_vec(eval_spatial(polys, qpts, layer = "val")),
                 polygon_region = eval_spatial(polys, qpts, layer = "region")),
             description = "inlabru::eval_spatial of a terra raster (edges, outside points, per-point layers) and sf polygons; bru_fill_missing")

## Poisson counts at points with raster covariates; some points fall in
## missing cells, which inlabru fills from the nearest non-missing cell.
set.seed(20270103)
d <- data.frame(x = round(runif(50, 0, 10), 3), y = round(runif(50, 0, 8), 3))
dsf <- st_as_sf(d, coords = c("x", "y"), remove = FALSE)
cov_e <- bru_fill_missing(r, dsf, eval_spatial(r, dsf, layer = "elev"), layer = "elev")
cov_t <- bru_fill_missing(r, dsf, eval_spatial(r, dsf, layer = "temp"), layer = "temp")
dsf$count <- rpois(50, exp(0.5 + 0.4 * cov_e - 0.8 * cov_t))
fit <- bru(~ Intercept(1) + elev(r, model = "linear") + tmp(r, main_layer = "temp", model = "linear"),
           bru_obs(count ~ ., family = "poisson", data = dsf), options = bru_golden_options)
write_golden("bru_spatial",
             inputs = c(raster_inputs, list(x = golden_vec(d$x), y = golden_vec(d$y), count = golden_vec(dsf$count),
                                            components = "~ Intercept(1) + elev(r, model = \"linear\") + tmp(r, main_layer = \"temp\", model = \"linear\")")),
             output = bru_extract(fit),
             description = "inlabru, Poisson counts with two raster covariate layers (by label and main_layer), missing cells filled")

## Binomial block counts whose probability is the weighted average of the
## pixels' probabilities (aggregate = "logitaverage").
set.seed(20270104)
pix <- data.frame(x = round(rnorm(60), 4), .block = rep(1:12, each = 5), weight = round(runif(60, 0.5, 1.5), 3))
p <- sapply(split(pix, pix$.block), function(q) weighted.mean(plogis(-0.3 + 1.2 * q$x), q$weight))
blk <- data.frame(.block = 1:12, Ntrials = 20)
blk$y <- rbinom(12, 20, p)
fit <- bru(~ Intercept(1) + beta(x, model = "linear"),
           bru_obs(y ~ Intercept + beta, family = "binomial", Ntrials = blk$Ntrials, data = pix, response_data = blk,
                   aggregate = "logitaverage"),
           options = bru_golden_options)
write_golden("bru_logitaverage",
             inputs = list(pixels = as.list(pix), blocks = as.list(blk),
                           components = "~ Intercept(1) + beta(x, model = \"linear\")", aggregate = "logitaverage"),
             output = bru_extract(fit),
             description = "inlabru, binomial block counts with pixel probabilities averaged (aggregate = \"logitaverage\")")

## Block totals of pixel probabilities: Poisson counts with mean
## sum(w plogis(eta)) (logitsum_log), and Gaussian values (logitsum_identity).
set.seed(20270105)
pix2 <- data.frame(x = round(rnorm(60), 4), .block = rep(1:15, each = 4), weight = round(runif(60, 1, 5), 3))
mu <- sapply(split(pix2, pix2$.block), function(q) sum(q$weight * plogis(0.2 + 0.9 * q$x)))
blk2 <- data.frame(.block = 1:15)
blk2$count <- rpois(15, mu)
blk2$z <- round(mu + rnorm(15, sd = 0.3), 4)
fit <- bru(~ Intercept(1) + beta(x, model = "linear"),
           bru_obs(count ~ Intercept + beta, family = "poisson", data = pix2, response_data = blk2,
                   aggregate = "logitsum_log"),
           options = bru_golden_options)
write_golden("bru_logitsum_log",
             inputs = list(pixels = as.list(pix2), blocks = as.list(blk2),
                           components = "~ Intercept(1) + beta(x, model = \"linear\")", aggregate = "logitsum_log"),
             output = bru_extract(fit),
             description = "inlabru, Poisson block counts with mean sum(w plogis(eta)) (aggregate = \"logitsum_log\")")
fit <- bru(~ Intercept(1) + beta(x, model = "linear"),
           bru_obs(z ~ Intercept + beta, family = "gaussian", data = pix2, response_data = blk2,
                   aggregate = "logitsum_identity"),
           options = bru_golden_options)
write_golden("bru_logitsum_identity",
             inputs = list(pixels = as.list(pix2), blocks = as.list(blk2),
                           components = "~ Intercept(1) + beta(x, model = \"linear\")", aggregate = "logitsum_identity"),
             output = bru_extract(fit),
             description = "inlabru, Gaussian block values sum(w plogis(eta)) (aggregate = \"logitsum_identity\")")

## iid effects with an Exponential(1) marginal, scaled by row weights after
## the transform (bm_pipe: core, marginal, scale).
set.seed(20270106)
d2 <- data.frame(g = rep(1:10, each = 5), w = round(runif(50, 0.5, 2), 3))
u <- rexp(10, 1)
d2$y <- round(1 + d2$w * u[d2$g] + rnorm(50, sd = 0.3), 4)
fit <- bru(~ Intercept(1) + field(g, w, model = "iid", hyper = list(prec = list(initial = 0, fixed = TRUE)),
                                  marginal = bm_marginal(qexp, pexp, dexp, rate = 1)),
           bru_obs(y ~ ., family = "gaussian", data = d2), options = bru_golden_options)
write_golden("bru_weights_marginal",
             inputs = list(data = as.list(d2),
                           components = "~ Intercept(1) + field(g, w, model = \"iid\", fixed precision 1, marginal = Exp(1))"),
             output = bru_extract(fit),
             description = "inlabru, iid effects with an Exponential(1) marginal scaled by weights, Gaussian data")

## The 1-D LGCP of lgcp.R (same seed and points), with the compressed
## Poisson-process likelihood; then with point weights.
set.seed(20261210)
lambda1 <- function(x) exp(1 + 0.25 * x - 0.03 * x^2)
cand <- runif(rpois(1, 10 * 5), 0, 10)
x <- round(sort(cand[runif(length(cand)) < lambda1(cand) / 5]), 3)
mesh1 <- fm_mesh_1d(seq(0, 10, by = 1))
compressed <- c(bru_golden_options, list(bru_compress_cp = TRUE))
fit <- lgcp(~ Intercept(1) + beta(x, model = "linear"), data = data.frame(x = x), formula = x ~ .,
            domain = list(x = mesh1), options = compressed)
set.seed(20270107)
w <- round(runif(length(x), 0.5, 1.5), 3)
fit_w <- lgcp(~ Intercept(1) + beta(x, model = "linear"), data = data.frame(x = x, w = w), formula = x ~ .,
              domain = list(x = mesh1), weights = w, options = compressed)
write_golden("lgcp_1d_compressed", inputs = list(x = golden_vec(x), w = golden_vec(w), knots = golden_vec(mesh1$loc)),
             output = list(unweighted = bru_extract(fit), weighted = bru_extract(fit_w)),
             description = "inlabru::lgcp_1d with bru_compress_cp = TRUE: unweighted, and with point weights")
