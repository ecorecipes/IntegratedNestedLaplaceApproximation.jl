## inla.cpo: R-INLA's refits of the observations whose CPO failed.
##
## R-INLA's inla.cpo reruns the fit with control.expert's cpo.manual and
## cpo.idx, which the official program reads only in classic mode
## (inla-classic.c): in compact mode each rerun was the fit itself, from its
## mode. R-INLA with the fixes (fix/095-inla-cpo-compact-mode) refits without the observation in
## compact mode, as the package does. Recorded, for a Poisson model (two
## failures and an outlier) and a Gaussian one (an outlier):
## * the fits with cpo, and R's inla.cpo of the Poisson fit;
## * R's refits with the observation's response NA, from the fit's mode
##   (control.mode as inla.cpo sets it), each with the Gaussian predictor at
##   the observation per configuration (configs' Predictor) and their
##   weights (configs' log.posterior, pruned at 0.999 as R-INLA mixes them);
## * the CPO and PIT of the observation from them, by integrate(), mixed
##   over the configurations; the PIT also with R-INLA's approximation of
##   the Gaussian distribution function, as R-INLA's PIT values take it.
## (R-INLA's classic mode integrates them by Simpson's rule over the
## predictor's mean ± 5 sd, which misses an outlier's CPO: 1.3e-32 for
## 5.1e-32 at the Poisson's, 4.3e-148 for 6.9e-16 at the Gaussian's.)
## Deterministic, TAUCS.
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(2)
n <- 30
d <- data.frame(x = round(rnorm(n), 3), g = sample(1:5, n, replace = TRUE), E = round(runif(n, 0.5, 2), 2))
d$y <- rpois(n, d$E * exp(0.8 + 0.5 * d$x + c(0.3, -0.2, 0.1, -0.3, 0.2)[d$g]))
d$y[5] <- 40
d$z <- round(1 + 0.5 * d$x + sin(1:n / 4) + rnorm(n, sd = 0.3), 3)
d$z[7] <- 6
d$t <- 1:n

fit_poisson <- function(data, ...) {
    golden_inla(y ~ 1 + x + f(g, model = "iid"), family = "poisson", E = data$E, data = data, ...)
}
fit_gaussian <- function(data, ...) golden_inla(z ~ 1 + x + f(t, model = "rw1"), family = "gaussian", data = data, ...)

## The summaries, modes and marginal likelihoods (not the configurations and marginals).
extract <- function(r) {
    out <- golden_extract(r)
    out[c("configs", "marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar")] <- NULL
    out
}
with_cpo <- function(r) c(extract(r), list(cpo = list(cpo = r$cpo$cpo, pit = r$cpo$pit, failure = r$cpo$failure)))

## R-INLA's mixing weights: exp(log.posterior), the largest kept until they
## hold 0.999 of the mass (GMRFLib_density_prune_weights).
pruned_weights <- function(lp) {
    w <- exp(lp - max(lp))
    w <- w / sum(w)
    kept <- numeric(length(w))
    total <- 0
    for (k in order(w, decreasing = TRUE)) {
        if (total < 0.999) {
            kept[k] <- w[k]
            total <- total + w[k]
        }
    }
    kept / sum(kept)
}

## integrate(), split at the mode of the integrand (found between the
## predictor's mean and the likelihood's maximum).
exact <- function(loglik, cdf, cdf_rinla, m, s, peak) {
    lg <- function(x) loglik(x) + dnorm(x, m, s, log = TRUE)
    mode <- optimize(lg, sort(c(m, peak)) + c(-10, 10) * s, maximum = TRUE, tol = 1e-12)$maximum
    c0 <- lg(mode)
    part <- function(f, a, b) integrate(f, a, b, rel.tol = 1e-12, subdivisions = 1000L)$value
    split <- function(f) part(f, -Inf, mode) + part(f, mode, Inf)
    c(cpo = exp(c0) * split(function(x) exp(lg(x) - c0)),
      pit = split(function(x) cdf(x) * dnorm(x, m, s)),
      pit_rinla = split(function(x) cdf_rinla(x) * dnorm(x, m, s)))
}

## The refit without observation i, from the fit's mode, and the CPO and PIT
## of observation i from it; `term(theta)` gives the observation's
## log-likelihood and its distribution function (by R-INLA's rule and exact)
## at the configuration's hyperparameters.
refit <- function(r, fit, data, response, i, term) {
    di <- data
    di[[response]][i] <- NA
    ri <- fit(di, control.mode = list(theta = r$mode$theta, x = r$mode$x, restart = TRUE))
    cs <- ri$misc$configs$config
    m <- sapply(cs, function(k) k$Predictor[i, "mean"])
    v <- sapply(cs, function(k) k$Predictor[i, "variance"])
    lp <- sapply(cs, function(k) k$log.posterior)
    p <- pruned_weights(lp)
    values <- sapply(seq_along(cs), function(k) {
        f <- term(cs[[k]]$theta)
        exact(f$loglik, f$cdf, f$cdf_rinla, m[k], sqrt(v[k]), f$peak)
    })
    mix <- function(row) sum(p * values[row, ])
    c(extract(ri), list(index = i,
                        predictor = list(mean = m, variance = v, log_posterior = lp, weight = p,
                                         theta = lapply(cs, function(k) k$theta)),
                        cpo = mix(1), pit = mix(2), pit_rinla = mix(3)))
}

poisson_term <- function(i) function(theta) {
    y <- d$y[i]
    E <- d$E[i]
    list(loglik = function(x) dpois(y, E * exp(x), log = TRUE), cdf = function(x) ppois(y, E * exp(x)),
         cdf_rinla = function(x) ppois(y, E * exp(x)), peak = log(max(y, 0.5) / E))
}
## R-INLA's Gaussian PIT: its approximation of Phi (inla_cdf_normal_fast).
cdf_normal_fast <- function(x) {
    p <- 0.5 + 0.5 * sqrt(-expm1(x * x * -0.6266570686577502))
    ifelse(x > 0, p, 1 - p)
}
gaussian_term <- function(i) function(theta) {
    y <- d$z[i]
    tau <- exp(theta[1])
    list(loglik = function(x) dnorm(y, x, 1 / sqrt(tau), log = TRUE), cdf = function(x) pnorm(y, x, 1 / sqrt(tau)),
         cdf_rinla = function(x) cdf_normal_fast((y - x) * sqrt(tau)), peak = y)
}

r <- fit_poisson(d, control.compute = list(cpo = TRUE))
rr <- INLA::inla.cpo(r, mc.cores = 1, verbose = FALSE)
poisson <- list(
    fit = with_cpo(r),
    rinla_inla_cpo = list(index = which(r$cpo$failure > 0), cpo = rr$cpo$cpo, pit = rr$cpo$pit, failure = rr$cpo$failure),
    refits = lapply(c(which(r$cpo$failure > 0), 5), function(i) refit(r, fit_poisson, d, "y", i, poisson_term(i))))

rg <- fit_gaussian(d, control.compute = list(cpo = TRUE))
gaussian <- list(fit = with_cpo(rg), refits = list(refit(rg, fit_gaussian, d, "z", 7, gaussian_term(7))))

write_golden("inla_cpo",
             inputs = list(data = as.list(d)),
             output = list(poisson = poisson, gaussian = gaussian),
             description = "inla.cpo: R-INLA's compact no-op, and refits without the observation with their CPO and PIT")
