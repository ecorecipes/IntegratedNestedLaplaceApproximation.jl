## inla()'s lp.scale with control.lp.scale: hyperparameters beta[k] that scale
## the offset-free linear predictor of groups of observations in the
## likelihood, for test/frontend/test_lp_scale.jl (deterministic, TAUCS).
##
## Poisson with E, an offset, an iid term and three groups (1, 2 and
## unscaled), with the model criteria; the same with control.lp.scale (a
## prior for beta[1], beta[2] fixed); a Gaussian and a binomial (logit) fit.
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20261130)
n <- 60
d <- data.frame(x = round(rnorm(n), 3), E = round(runif(n, 0.5, 2), 2), o = round(rnorm(n, 0, 0.2), 3),
                t = rep(1:10, 6), g = rep(c(1, 2, NA), each = 20))
beta <- c(1.5, 0.6, 1)[ifelse(is.na(d$g), 3, d$g)]
u <- rnorm(10, 0, 0.3)
d$y <- rpois(n, d$E * exp(d$o + beta * (0.3 + 0.5 * d$x + u[d$t])))
d$z <- round(1 + beta * (0.5 * d$x) + rnorm(n, 0, 0.3), 3)
d$N <- rep(c(5, 8), 30)
d$k <- rbinom(n, d$N, plogis(beta * (0.2 + 0.8 * d$x)))

extract <- function(r) {
    out <- golden_extract(r)
    out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar")] <- NULL
    out
}
poisson <- extract(golden_inla(y ~ 1 + x + f(t, model = "iid"), family = "poisson", E = E, offset = o, data = d,
                               lp.scale = g, control.compute = list(dic = TRUE, cpo = TRUE, waic = TRUE)))
control <- extract(golden_inla(y ~ 1 + x, family = "poisson", E = E, offset = o, data = d, lp.scale = g,
                               control.lp.scale = list(hyper = list(theta1 = list(prior = "normal", param = c(1, 1)),
                                                                    theta2 = list(initial = 0.5, fixed = TRUE)))))
gaussian <- extract(golden_inla(z ~ 1 + x, family = "gaussian", data = d, lp.scale = g))
binomial <- extract(golden_inla(k ~ 1 + x, family = "binomial", Ntrials = N, data = d, lp.scale = g))

write_golden("lp_scale",
             inputs = list(data = list(x = d$x, E = d$E, o = d$o, t = d$t, g = d$g, y = d$y, z = d$z, N = d$N, k = d$k)),
             output = list(poisson = poisson, control = control, gaussian = gaussian, binomial = binomial),
             description = "inla()'s lp.scale and control.lp.scale: Poisson (offset, iid, criteria), Gaussian, binomial")
