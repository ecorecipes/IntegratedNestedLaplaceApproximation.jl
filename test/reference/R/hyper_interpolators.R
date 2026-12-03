## control.inla's interpolators of the hyperparameters' marginals
## (GMRFLib_ai_marginal_one_hyperparamter, approx-inference.c): "ccd" (the
## split Gaussian along the line of conditional means, the default with more
## than one hyperparameter), "gaussian" (N(θ*, Σkk)), "ccdintegrate" (the
## split Gaussian integrated over the other hyperparameters) and "nearest",
## "linear", "quadratic" and "weighted.distance" (log π̃ at the design's
## configurations interpolated, then integrated over the others), the
## integrals by integrator.c's adapt_integrate with numint.maxfeval,
## numint.relerr and numint.abserr. Poisson models with one hyperparameter
## (no integral), two (integrals in one dimension, Gauss-Kronrod; the grid
## design) and a Gaussian model with three (in two, Genz-Malik; the CCD
## design); each interpolator with R-INLA's numint defaults, and two with
## others. Deterministic, TAUCS.
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20261201)
n <- 120
d <- data.frame(x = round(rnorm(n), 3), g = sample(1:6, n, replace = TRUE), t = sample(1:15, n, replace = TRUE),
                E = round(runif(n, 0.5, 2), 2))
eta <- 0.3 + 0.4 * d$x + c(0.4, -0.3, 0.2, -0.2, 0.1, -0.2)[d$g] + sin(d$t / 3) / 2
d$y <- rpois(n, d$E * exp(eta))
d$z <- round(eta + rnorm(n, sd = 0.4), 3)

numint <- list(numint.maxfeval = 500, numint.relerr = 1e-3, numint.abserr = 1e-4)
fit <- function(model, interpolator, ...) {
    ci <- list(interpolator = interpolator, ...)
    switch(model,
           poisson1 = golden_inla(y ~ 1 + x + f(g, model = "iid"), family = "poisson", E = d$E, data = d,
                                  control.inla = ci),
           poisson = golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1", values = 1:15),
                                 family = "poisson", E = d$E, data = d, control.inla = ci),
           gaussian = golden_inla(z ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1", values = 1:15),
                                  family = "gaussian", data = d, control.inla = ci))
}
## The fit with R-INLA's default interpolator, without its configurations.
base <- function(r) {
    out <- golden_extract(r)
    out$configs <- NULL
    out
}
## The hyperparameters' marginals and summaries, and the mode they are from.
hyper <- function(r) {
    out <- golden_extract(r)
    out <- out[c("internal_marginals_hyperpar", "marginals_hyperpar", "internal_summary_hyperpar", "summary_hyperpar",
                 "rerun_noise")]
    out$theta <- golden_vec(r$mode$theta)
    out
}

interpolators <- c("gaussian", "ccdintegrate", "nearest", "linear", "quadratic", "weighted.distance")
output <- list()
for (model in c("poisson1", "poisson", "gaussian")) {
    out <- list(auto = base(fit(model, "auto")))
    for (interpolator in interpolators) {
        out[[interpolator]] <- hyper(fit(model, interpolator))
    }
    for (interpolator in c("ccdintegrate", "linear")) {
        out[[paste0(interpolator, "_numint")]] <- hyper(do.call(fit, c(list(model, interpolator), numint)))
    }
    output[[model]] <- out
}

write_golden("hyper_interpolators",
             inputs = list(data = as.list(d), interpolators = interpolators,
                           numint = list(maxfeval = numint$numint.maxfeval, relerr = numint$numint.relerr,
                                         abserr = numint$numint.abserr)),
             output = output,
             description = "control.inla's interpolators of the hyperparameters' marginals, with numint's tolerances")
