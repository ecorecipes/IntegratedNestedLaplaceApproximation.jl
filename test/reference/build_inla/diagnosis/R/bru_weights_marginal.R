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
