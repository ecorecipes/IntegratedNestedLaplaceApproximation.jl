## inlabru's warm restarts: bru_rerun() continues a fit's iterated INLA from
## its last linearisation point (repeated), starting R-INLA at the previous
## final run's mode$theta (its best design point) and mode$x, with h and the
## tolerance shrinking on from that run's.
##   bru_rerun_m2: Gaussian data, Intercept + exp(beta) * x + rw1 field (two
##                 hyperparameters; mode$theta is a design point far from the
##                 held mode);
##   bru_rerun_poisson: Poisson data, the same predictor (one hyperparameter);
##   bru_rerun_linear: an additive Poisson model (one INLA run each);
##   bru_rerun_max_iter: bru_rerun(<poisson fit>, options = list(bru_max_iter = 2)).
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
                    n_inla = length(fit$bru_iinla$states),
                    track = lapply(split(fit$bru_iinla$track, fit$bru_iinla$track$iteration),
                                   function(t) list(effect = t$effect, mode = golden_vec(t$mode),
                                                    sd = golden_vec(t$sd))))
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

## What the rerun starts from: the previous fit's run count and final run.
first_run <- function(fit) {
    list(n_inla = length(fit$bru_iinla$states),
         mode_theta = golden_vec(fit$mode$theta),
         h = fit$.args$control.inla$h, tolerance = fit$.args$control.inla$tolerance,
         opt_directions_null = is.null(fit$misc$opt.directions))
}

set.seed(20270201)
d <- data.frame(x = round(rnorm(60), 4), t = rep(1:20, 3), g = rep(1:6, each = 10))
field <- cumsum(rnorm(20, sd = 0.3))
d$y <- round(1 + exp(0.4) * d$x + field[d$t] + rnorm(60, sd = 0.5), 4)
cmp <- ~ Intercept(1) + beta(1) + field(t, model = "rw1")
obs <- bru_obs(y ~ Intercept + exp(beta) * x + field, family = "gaussian", data = d)
fit <- bru(cmp, obs, options = bru_golden_options)
rerun <- bru_rerun(fit)
write_golden("bru_rerun_m2",
             inputs = list(data = as.list(d),
                           components = "~ Intercept(1) + beta(1) + field(t, model = \"rw1\")",
                           formula = "y ~ Intercept + exp(beta) * x + field"),
             output = c(bru_extract(rerun), list(first = first_run(fit))),
             description = "inlabru, bru_rerun() of a Gaussian fit with predictor Intercept + exp(beta) * x + rw1 field")
## bru(..., options = list(bru_initial = fit)) would continue `fit` the same
## way with the new call's options, but inlabru 2.15.0.9007 stops in
## collect_misc_info (c.bru_log: "non-numeric argument to binary operator");
## the port's `initial = fit` is checked against bru_rerun_m2.

set.seed(20270301)
dp <- data.frame(x = round(rnorm(40), 4), t = rep(1:10, 4))
fp <- cumsum(rnorm(10, sd = 0.3))
dp$y <- rpois(40, exp(0.5 + exp(-0.3) * dp$x + fp[dp$t]))
cmp_p <- ~ Intercept(1) + beta(1) + field(t, model = "rw1")
obs_p <- bru_obs(y ~ Intercept + exp(beta) * x + field, family = "poisson", data = dp)
fit_p <- bru(cmp_p, obs_p, options = bru_golden_options)
write_golden("bru_rerun_poisson",
             inputs = list(data = as.list(dp),
                           components = "~ Intercept(1) + beta(1) + field(t, model = \"rw1\")",
                           formula = "y ~ Intercept + exp(beta) * x + field"),
             output = c(bru_extract(bru_rerun(fit_p)), list(first = first_run(fit_p))),
             description = "inlabru, bru_rerun() of a Poisson fit with predictor Intercept + exp(beta) * x + rw1 field")
write_golden("bru_rerun_max_iter",
             inputs = list(data = as.list(dp),
                           components = "~ Intercept(1) + beta(1) + field(t, model = \"rw1\")",
                           formula = "y ~ Intercept + exp(beta) * x + field", max_iter = 2L),
             output = c(bru_extract(bru_rerun(fit_p, options = list(bru_max_iter = 2))), list(first = first_run(fit_p))),
             description = "inlabru, bru_rerun(fit, options = list(bru_max_iter = 2)) of the bru_rerun_poisson fit")

set.seed(20270401)
dl <- data.frame(x = round(rnorm(30), 4), t = rep(1:10, 3))
fl <- cumsum(rnorm(10, sd = 0.3))
dl$y <- rpois(30, exp(0.3 + 0.5 * dl$x + fl[dl$t]))
fit_l <- bru(~ Intercept(1) + x + field(t, model = "rw1"),
             bru_obs(y ~ ., family = "poisson", data = dl), options = bru_golden_options)
write_golden("bru_rerun_linear",
             inputs = list(data = as.list(dl), components = "~ Intercept(1) + x + field(t, model = \"rw1\")"),
             output = c(bru_extract(bru_rerun(fit_l)), list(first = first_run(fit_l))),
             description = "inlabru, bru_rerun() of an additive Poisson fit (one INLA run each)")
