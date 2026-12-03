## inlabru's observation conveniences and its harmonics mapper.
##   bru_logitaverage_log:      Poisson block counts with mean E sum(w' plogis(eta)),
##                              the weights rescaled to sum to 1 in each block
##                              (aggregate = bm_logitsum(rescale = TRUE, link = "log"));
##   bru_logitaverage_identity: Gaussian block values sum(w' plogis(eta)), the block's
##                              average probability (link = "identity");
##   bru_response_block:        binomial counts of named regions, the pixels' character
##                              blocks matched to the response's (.block);
##   bru_agg_samplers:          Poisson counts in five intervals of a 1-D domain, each the
##                              log-sum-exp of the intensity over fm_int(domain, samplers)
##                              (family = "poisson", not "cp");
##   bru_harmonics:             a seasonal effect on the cos/sin basis of
##                              bm_harmonics(order = 2, scaling, intercept = FALSE, interval).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(inlabru)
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

## Block averages of pixel probabilities, as the log of the average (Poisson
## counts out of E = 20) and as the average itself (Gaussian values).
set.seed(20270501)
pix <- data.frame(x = round(rnorm(60), 4), .block = rep(1:15, each = 4), weight = round(runif(60, 1, 5), 3))
p <- sapply(split(pix, pix$.block), function(q) weighted.mean(plogis(0.2 + 0.9 * q$x), q$weight))
blk <- data.frame(.block = 1:15, E = 20)
blk$count <- rpois(15, 20 * p)
blk$z <- round(p + rnorm(15, sd = 0.05), 4)
fit <- bru(~ Intercept(1) + beta(x, model = "linear"),
           bru_obs(count ~ Intercept + beta, family = "poisson", E = E, data = pix, response_data = blk,
                   aggregate = bm_logitsum(rescale = TRUE, link = "log")),
           options = bru_golden_options)
write_golden("bru_logitaverage_log",
             inputs = list(pixels = as.list(pix), blocks = as.list(blk),
                           components = "~ Intercept(1) + beta(x, model = \"linear\")",
                           aggregate = "bm_logitsum(rescale = TRUE, link = \"log\")"),
             output = bru_extract(fit),
             description = "inlabru, Poisson block counts with mean E times the block's average probability (rescaled logitsum, log link)")
fit <- bru(~ Intercept(1) + beta(x, model = "linear"),
           bru_obs(z ~ Intercept + beta, family = "gaussian", data = pix, response_data = blk,
                   aggregate = bm_logitsum(rescale = TRUE, link = "identity")),
           options = bru_golden_options)
write_golden("bru_logitaverage_identity",
             inputs = list(pixels = as.list(pix), blocks = as.list(blk),
                           components = "~ Intercept(1) + beta(x, model = \"linear\")",
                           aggregate = "bm_logitsum(rescale = TRUE, link = \"identity\")"),
             output = bru_extract(fit),
             description = "inlabru, Gaussian block values, the block's average probability (rescaled logitsum, identity link)")

## Named regions: the pixels' blocks are region names, matched to the
## response's (in another order).
set.seed(20270502)
regions <- c("north", "east", "south", "west", "centre", "coast")
pix2 <- data.frame(x = round(rnorm(48), 4), .block = rep(regions, each = 8), weight = round(runif(48, 0.5, 1.5), 3))
p2 <- sapply(regions, function(r) {
    q <- pix2[pix2$.block == r, ]
    weighted.mean(plogis(-0.2 + 1.1 * q$x), q$weight)
})
resp <- data.frame(.block = rev(regions), Ntrials = 25)
resp$y <- rbinom(6, 25, p2[resp$.block])
fit <- bru(~ Intercept(1) + beta(x, model = "linear"),
           bru_obs(y ~ Intercept + beta, family = "binomial", Ntrials = Ntrials, data = pix2, response_data = resp,
                   aggregate = "logitaverage"),
           options = bru_golden_options)
write_golden("bru_response_block",
             inputs = list(pixels = as.list(pix2), blocks = as.list(resp),
                           components = "~ Intercept(1) + beta(x, model = \"linear\")", aggregate = "logitaverage"),
             output = bru_extract(fit),
             description = "inlabru, binomial counts of named regions: character pixel blocks matched to the response's .block")

## Counts in intervals of a 1-D domain: the intensity's integral over each
## interval as the log-sum-exp over its integration points.
set.seed(20270503)
mesh1 <- fm_mesh_1d(seq(0, 10, by = 1))
bins <- rbind(c(0, 2), c(2, 3.5), c(3.5, 6), c(6, 8), c(8, 10))
lambda <- function(x) exp(1 + 0.15 * x)
counts <- vapply(seq_len(nrow(bins)), function(i) rpois(1, integrate(lambda, bins[i, 1], bins[i, 2])$value), 1)
cnt <- data.frame(count = counts)
fit <- bru(~ Intercept(1) + beta(x, model = "linear"),
           bru_obs(count ~ Intercept + beta, family = "poisson", response_data = cnt,
                   domain = list(x = mesh1), samplers = list(x = bins), aggregate = "logsumexp"),
           options = bru_golden_options)
write_golden("bru_agg_samplers",
             inputs = list(knots = golden_vec(mesh1$loc), bins = golden_matrix(bins), counts = as.list(cnt),
                           components = "~ Intercept(1) + beta(x, model = \"linear\")", aggregate = "logsumexp"),
             output = bru_extract(fit),
             description = "inlabru, Poisson counts in intervals: log-sum-exp of the intensity over fm_int(domain, samplers)")

## A seasonal effect on two harmonics of a 52-week period, scaled.
set.seed(20270504)
dh <- data.frame(week = rep(1:52, 2))
dh$y <- round(2 + 0.8 * cos(2 * pi * dh$week / 52) - 0.5 * sin(4 * pi * dh$week / 52) + rnorm(104, sd = 0.4), 4)
fit <- bru(~ Intercept(1) +
               season(week, model = "iid",
                      mapper = bm_harmonics(order = 2, scaling = c(1, 0.5), intercept = FALSE, interval = c(0, 52)),
                      hyper = list(prec = list(initial = 0, fixed = TRUE))),
           bru_obs(y ~ ., family = "gaussian", data = dh), options = bru_golden_options)
write_golden("bru_harmonics",
             inputs = list(data = as.list(dh), order = 2L, scaling = c(1, 0.5), intercept = FALSE, interval = c(0, 52),
                           components = "~ Intercept(1) + season(week, model = \"iid\", mapper = bm_harmonics(...))"),
             output = bru_extract(fit),
             description = "inlabru, a seasonal effect on bm_harmonics(order = 2, scaling = c(1, 0.5), intercept = FALSE, interval = c(0, 52))")
