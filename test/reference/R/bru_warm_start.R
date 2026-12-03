## inlabru's warm-started INLA runs with several hyperparameters: run k >= 2
## starts R-INLA's optimiser from the previous run's direction basis
## (use.directions = misc$opt.directions), and the final run holds the mode
## (restart = FALSE), so its Hessian is taken along the coordinate axes.
##   bru_nonlinear_m2: Gaussian data, Intercept + exp(beta) * x + rw1 field
##                     (Gaussian and rw1 precisions);
##   bru_nonlinear_m3: the same with an iid group effect (three precisions,
##                     CCD design in the final run).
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

set.seed(20270201)
d <- data.frame(x = round(rnorm(60), 4), t = rep(1:20, 3), g = rep(1:6, each = 10))
field <- cumsum(rnorm(20, sd = 0.3))
d$y <- round(1 + exp(0.4) * d$x + field[d$t] + rnorm(60, sd = 0.5), 4)
fit <- bru(~ Intercept(1) + beta(1) + field(t, model = "rw1"),
           bru_obs(y ~ Intercept + exp(beta) * x + field, family = "gaussian", data = d),
           options = bru_golden_options)
write_golden("bru_nonlinear_m2",
             inputs = list(data = as.list(d),
                           components = "~ Intercept(1) + beta(1) + field(t, model = \"rw1\")",
                           formula = "y ~ Intercept + exp(beta) * x + field"),
             output = bru_extract(fit),
             description = "inlabru, Gaussian data with predictor Intercept + exp(beta) * x + rw1 field (two hyperparameters)")

set.seed(20270202)
u <- rnorm(6, sd = 0.7)
d$y <- round(1 + exp(0.4) * d$x + field[d$t] + u[d$g] + rnorm(60, sd = 0.5), 4)
fit <- bru(~ Intercept(1) + beta(1) + field(t, model = "rw1") + grp(g, model = "iid"),
           bru_obs(y ~ Intercept + exp(beta) * x + field + grp, family = "gaussian", data = d),
           options = bru_golden_options)
write_golden("bru_nonlinear_m3",
             inputs = list(data = as.list(d),
                           components = "~ Intercept(1) + beta(1) + field(t, model = \"rw1\") + grp(g, model = \"iid\")",
                           formula = "y ~ Intercept + exp(beta) * x + field + grp"),
             output = bru_extract(fit),
             description = "inlabru, Gaussian data with predictor Intercept + exp(beta) * x + rw1 field + iid group (three hyperparameters)")
