## control.update with a Wishart prior: correlated random intercepts and
## slopes, as iid2d (and a copy) and as intslope, fitted to the first ten
## subjects and updated with the other six, as inla.cut refits a group with
## the posterior of the hyperparameters of the others. The update's density
## is the prior of all the hyperparameters, so that the Wishart prior's
## Jacobian is not added either (R-INLA with the fixes,
## fix/129-update-prior-keeps-wishart-jacobian). Deterministic, TAUCS.
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20261206)
m <- 16
d <- data.frame(id = rep(1:m, each = 5), t = rep(0:4, m))
b <- matrix(rnorm(2 * m), m) %*% chol(matrix(c(1, 0.3, 0.3, 0.25), 2))
d$y <- round(1 + b[d$id, 1] + (0.5 + b[d$id, 2]) * d$t + rnorm(nrow(d), sd = 0.5), 3)
d$slope <- d$id + m
first <- d[d$id <= 10, ]
second <- d[d$id > 10, ]

wishart <- list(theta1 = list(prior = "wishart2d", param = c(4, 1, 1, 0)))
iid2d <- function(data, ...) {
    golden_inla(y ~ 1 + t + f(id, model = "iid2d", n = 2 * m, hyper = wishart) + f(slope, t, copy = "id"),
                data = data, family = "gaussian", ...)
}
intslope <- function(data, ...) {
    data$idx <- seq_len(nrow(data))
    golden_inla(y ~ 1 + f(idx, model = "intslope",
                          args.intslope = list(subject = data$id, strata = rep(1, nrow(data)), covariates = data$t)),
                data = data, family = "gaussian", ...)
}
## The summaries, modes, marginal likelihoods and misc (not the configurations and marginals).
extract <- function(r) {
    out <- golden_extract(r)
    out[c("configs", "marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar")] <- NULL
    out
}

r1 <- iid2d(first)
r2 <- iid2d(second, control.update = list(result = r1))
s1 <- intslope(first)
s2 <- intslope(second, control.update = list(result = s1))
write_golden("control_update_wishart",
             inputs = list(data = as.list(d)),
             output = list(iid2d = list(first = extract(r1), second = extract(r2)),
                           intslope = list(first = extract(s1), second = extract(s2))),
             description = "control.update with a Wishart prior (iid2d and a copy; intslope)")
