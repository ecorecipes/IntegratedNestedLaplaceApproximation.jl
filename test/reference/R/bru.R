## inlabru reference fits: a linear model (one INLA run), a non-linear
## predictor (iterated INLA, with the linearisation states and the track of
## each run's modes), and two observation models sharing a component.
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
    out$bru <- list(
        inlabru = as.character(packageVersion("inlabru")),
        states = lapply(fit$bru_iinla$states, function(s) lapply(s, golden_vec)),
        track = golden_df(fit$bru_iinla$track),
        n_inla = length(fit$bru_iinla$states)
    )
    out
}

set.seed(20261204)
n <- 40
d <- data.frame(x = round(rnorm(n), 4), t = 1:n, g = rep(1:5, length.out = n))
d$y <- rpois(n, exp(0.3 + 0.5 * d$x + 0.3 * sin(d$t / 6) + c(-0.2, 0, 0.3, 0.1, -0.1)[d$g]))
d$y[c(7, 22)] <- NA
fit <- bru(~ Intercept(1) + x + field(t, model = "rw1") + grp(g, model = "iid"),
           bru_obs(y ~ ., family = "poisson", data = d), options = bru_golden_options)
write_golden("bru_linear",
             inputs = list(data = as.list(d),
                           components = "~ Intercept(1) + x + field(t, model = \"rw1\") + grp(g, model = \"iid\")",
                           formula = "y ~ .", family = "poisson"),
             output = bru_extract(fit),
             description = "inlabru, additive Poisson model: intercept, covariate, rw1 and iid, two NA responses")

set.seed(20261205)
d <- data.frame(x = round(rnorm(n), 4), t = 1:n)
d$y <- rpois(n, exp(0.5 + exp(-0.3) * d$x + 0.3 * sin(d$t / 5)))
fit <- bru(~ Intercept(1) + beta(1) + field(t, model = "rw1"),
           bru_obs(y ~ Intercept + exp(beta) * x + field, family = "poisson", data = d),
           options = bru_golden_options)
write_golden("bru_nonlinear",
             inputs = list(data = as.list(d), components = "~ Intercept(1) + beta(1) + field(t, model = \"rw1\")",
                           formula = "y ~ Intercept + exp(beta) * x + field", family = "poisson"),
             output = bru_extract(fit),
             description = "inlabru, non-linear Poisson predictor exp(beta) * x with an rw1 field (iterated INLA)")

set.seed(20261206)
da <- data.frame(t = seq(1, 30, by = 1))
da$y <- round(1 + sin(da$t / 4) + rnorm(nrow(da), sd = 0.3), 4)
db <- data.frame(t = seq(2, 30, by = 2))
db$count <- rpois(nrow(db), exp(0.4 + sin(db$t / 4)))
fit <- bru(~ Intercept(1) + field(t, model = "rw1") + b(1),
           bru_obs(y ~ Intercept + field, family = "gaussian", data = da),
           bru_obs(count ~ b + field, family = "poisson", data = db),
           options = bru_golden_options)
write_golden("bru_two_likelihoods",
             inputs = list(data_gaussian = as.list(da), data_poisson = as.list(db),
                           components = "~ Intercept(1) + field(t, model = \"rw1\") + b(1)",
                           formulas = c("y ~ Intercept + field", "count ~ b + field"),
                           families = c("gaussian", "poisson")),
             output = bru_extract(fit),
             description = "inlabru, Gaussian and Poisson observation models sharing an rw1 field")
