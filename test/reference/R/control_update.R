## control.update = list(result = r): the posterior of the hyperparameters of
## a fit as the joint prior of the next (inla_update_density, inla.c: the
## skewed Gaussian of the fit's θ design, from its mode, the Hessian's
## eigenvectors and eigenvalues and the skewness corrections), for a Poisson
## model with an iid and an rw1 term (two hyperparameters), fitted to one
## half of the data and updated with the other. Deterministic, TAUCS.
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20261203)
n <- 120
d <- data.frame(x = round(rnorm(n), 3), g = sample(1:6, n, replace = TRUE), t = sample(1:15, n, replace = TRUE),
                E = round(runif(n, 0.5, 2), 2))
d$y <- rpois(n, d$E * exp(0.3 + 0.4 * d$x + c(0.4, -0.3, 0.2, -0.2, 0.1, -0.2)[d$g] + sin(d$t / 3) / 2))
first <- d[1:60, ]
second <- d[61:120, ]

fit <- function(data, ...) {
    golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1", values = 1:15), family = "poisson",
                E = data$E, data = data, ...)
}
## The summaries, modes, marginal likelihoods and misc (not the configurations and marginals).
extract <- function(r) {
    out <- golden_extract(r)
    out[c("configs", "marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar")] <- NULL
    out
}

r1 <- fit(first)
r2 <- fit(second, control.update = list(result = r1))
## the update's density at the mode of r2, as inla_update_density computes it
## (R-INLA with the fixes, fix/096-control-update-normalisation: a product of split normals in the
## coordinates z of r's design, normalised), in R's arithmetic, and its
## integral over the hyperparameters
update_density <- function(theta, r) {
    z <- drop(t(r$misc$cov.intern.eigenvectors) %*% (theta - r$mode$theta)) / sqrt(r$misc$cov.intern.eigenvalues)
    sp <- r$misc$stdev.corr.positive
    sn <- r$misc$stdev.corr.negative
    sd <- ifelse(z > 0, sp, sn)
    log_nc <- sum(0.5 * log(2 * pi) + log((sp + sn) / 2) + 0.5 * log(r$misc$cov.intern.eigenvalues))
    sum(-0.5 * (z / sd)^2) - log_nc
}
grid <- expand.grid(a = seq(-12, 12, by = 0.05), b = seq(-12, 12, by = 0.05))
step <- 0.05^2
mass <- step * sum(exp(apply(as.matrix(grid), 1, function(z) {
    theta <- r1$mode$theta + drop(r1$misc$cov.intern.eigenvectors %*% (z * sqrt(r1$misc$cov.intern.eigenvalues)))
    update_density(theta, r1)
}))) * prod(sqrt(r1$misc$cov.intern.eigenvalues))

write_golden("control_update",
             inputs = list(data = as.list(d)),
             output = list(first = extract(r1), second = extract(r2),
                           update = list(density_at_mode = update_density(r2$mode$theta, r1), mass = mass)),
             description = "control.update: a Poisson fit's hyperparameter posterior as the prior of the next")
