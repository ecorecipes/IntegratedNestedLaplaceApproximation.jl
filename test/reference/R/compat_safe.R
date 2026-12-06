## R-INLA's safe mode (inla(safe = TRUE), its default; inla.core.safe): a fit
## whose Hessian of the hyperparameters' log posterior had negative
## eigenvalues, so that R-INLA made it diagonal (its covariance diagonal and not
## the identity), is run again from its mode by inla.rerun ("rerun to try to
## solve negative eigenvalue(s) in the Hessian"). A zero-inflated Poisson whose
## zero probability depends on a covariate in tens (0poisson, inla.mdata), on
## simulated data like the articles of brinla's PhD students:
##
##   compat_safe_off    safe = FALSE: the first run, whose Hessian is diagonal;
##   compat_safe_rerun  safe = TRUE: the run again from its mode.
##
##   Rscript test/reference/R/compat_safe.R
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(1)
n <- 600
d <- data.frame(fem = rbinom(n, 1, 0.46), mar = rbinom(n, 1, 0.66),
                kid5 = sample(0:3, n, TRUE, c(0.6, 0.25, 0.13, 0.02)), phd = round(runif(n, 1, 5), 2),
                ment = pmin(77, rnbinom(n, mu = 9, size = 1.2)))
eta <- 0.3 - 0.2 * d$fem + 0.1 * d$mar - 0.15 * d$kid5 + 0.02 * d$phd + 0.018 * d$ment
pzero <- plogis(-0.7 - 0.13 * d$ment)
d$art <- ifelse(runif(n) < pzero, 0L, rpois(n, exp(eta)))
d$E <- 1
zero_prior <- list(beta1 = list(param = c(0, 0.1)), beta2 = list(param = c(0, 0.1)))
fit <- function(safe) {
    INLA::inla(inla.mdata(cbind(art, E), cbind(1, ment)) ~ fem + mar + kid5 + phd + ment, family = "0poisson",
               data = d, control.family = list(hyper = zero_prior),
               control.compute = list(config = TRUE, internal.opt = FALSE, smtp = "taucs", dic = TRUE, waic = TRUE,
                                      cpo = TRUE),
               control.inla = list(cmin = 0), num.threads = "1:1", safe = safe)
}
diagonal <- function(r) {
    S <- r$misc$cov.intern
    nrow(S) > 1 && all(S[upper.tri(S)] == 0) && !all(diag(S) == 1)
}
off <- fit(FALSE)
if (!diagonal(off)) stop("the first run's Hessian is not diagonal: safe mode would not rerun")
on <- fit(TRUE)
if (diagonal(on)) stop("the rerun's Hessian is diagonal too")
if (!identical(on$mlik, fit(TRUE)$mlik)) stop("the safe run is not repeatable")
inputs <- list(data = as.list(d))
write_golden("compat_safe_off", inputs, golden_extract(off),
             description = "0poisson with its zero part's covariate in tens, safe = FALSE: a diagonal Hessian")
write_golden("compat_safe_rerun", inputs, golden_extract(on),
             description = "the same with safe = TRUE: inla.core.safe's inla.rerun from the first run's mode")
