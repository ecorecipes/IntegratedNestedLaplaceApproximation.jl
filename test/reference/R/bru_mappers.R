## inlabru reference fits for non-linear mappers and aggregated observations.
##   bru_marginal:   iid effects with an Exponential(1) marginal (bm_marginal),
##                   Gaussian data;
##   bru_aggregate:  Gaussian block averages of a pixel-level predictor;
##   bru_logsumexp:  Poisson counts of blocks, intensity aggregated by
##                   log-sum-exp with pixel weights.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(inlabru))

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

set.seed(20261230)
d <- data.frame(g = rep(1:10, each = 5))
u <- rexp(10, 1)
d$y <- round(1 + u[d$g] + rnorm(nrow(d), sd = 0.3), 4)
fit <- bru(~ Intercept(1) + field(g, model = "iid", hyper = list(prec = list(initial = 0, fixed = TRUE)),
                                  marginal = bm_marginal(qexp, pexp, dexp, rate = 1)),
           bru_obs(y ~ ., family = "gaussian", data = d), options = bru_golden_options)
write_golden("bru_marginal",
             inputs = list(data = as.list(d),
                           components = "~ Intercept(1) + field(g, model = \"iid\", fixed precision 1, marginal = Exp(1))"),
             output = bru_extract(fit),
             description = "inlabru, iid effects transformed to Exponential(1) marginals (bm_marginal), Gaussian data")

set.seed(20261231)
pix <- data.frame(x = round(rnorm(48), 4), .block = rep(1:12, each = 4), weight = round(runif(48, 0.5, 1.5), 3))
blk <- data.frame(.block = 1:12)
blk$y <- round(sapply(split(pix, pix$.block), function(p) weighted.mean(0.5 + 0.8 * p$x, p$weight)) +
               rnorm(12, sd = 0.1), 4)
fit <- bru(~ Intercept(1) + beta(x, model = "linear"),
           bru_obs(y ~ Intercept + beta, family = "gaussian", data = pix, response_data = blk, aggregate = "average"),
           options = bru_golden_options)
write_golden("bru_aggregate",
             inputs = list(pixels = as.list(pix), blocks = as.list(blk),
                           components = "~ Intercept(1) + beta(x, model = \"linear\")", aggregate = "average"),
             output = bru_extract(fit),
             description = "inlabru, Gaussian weighted block averages of a pixel-level predictor (aggregate = \"average\")")

set.seed(20261232)
pix <- data.frame(x = round(rnorm(60), 4), .block = rep(1:12, each = 5), weight = round(runif(60, 0.5, 1.5), 3))
blk <- data.frame(.block = 1:12)
blk$count <- rpois(12, sapply(split(pix, pix$.block), function(p) sum(p$weight * exp(1 + 0.5 * p$x))))
fit <- bru(~ Intercept(1) + beta(x, model = "linear"),
           bru_obs(count ~ Intercept + beta, family = "poisson", data = pix, response_data = blk,
                   aggregate = "logsumexp"),
           options = bru_golden_options)
write_golden("bru_logsumexp",
             inputs = list(pixels = as.list(pix), blocks = as.list(blk),
                           components = "~ Intercept(1) + beta(x, model = \"linear\")", aggregate = "logsumexp"),
             output = bru_extract(fit),
             description = "inlabru, Poisson block counts with intensity aggregated by log-sum-exp (pixel weights)")
