## Gaussian observations of a large fixed precision on data of tens, as
## deterministic R-INLA runs: iid effects observed through a likelihood of
## precision e^18, nearly without noise. R-INLA takes all-Gaussian data's log
## posterior at the mode with the fork's fix 131
## (https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits).
## The expansion about 0 that it replaces has terms of about
## e^18 sum(y^2)/2 = 1.4e12 that cancel, and constants from a three-point
## difference whose rounding it multiplies by y^2 (about 1 per observation).
##
## gaussian_large_precision:
## * fixed: the iid precision fixed at its true value 1/4, with the exact log
##   marginal likelihood (a normal density of y) at the hyperparameters as
##   given (`exact`) and as Model.ini holds them, to 7 significant digits
##   (`exact_ini`);
## * free: the iid precision estimated (its default prior).
##
## Usage (from the package root):
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript test/reference/R/gaussian_large_precision.R
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(1312)
n <- 50
y <- round(30 + rnorm(n, sd = 2), 4)
log_prec <- 18
prec_intercept <- 0.001

fit <- function(hyper) {
    r <- golden_inla(y ~ 1 + f(idx, model = "iid", hyper = hyper), data = list(y = y, idx = 1:n),
                     family = "gaussian", control.fixed = list(prec.intercept = prec_intercept),
                     control.family = list(hyper = list(prec = list(initial = log_prec, fixed = TRUE))))
    golden_extract(r)
}
## y ~ N(0, I/tau + I/prec + 11'/prec_intercept)
exact <- function(tau, prec) {
    S <- diag(n) / tau + diag(n) / prec + matrix(1 / prec_intercept, n, n)
    R <- chol(S)
    z <- backsolve(R, y, transpose = TRUE)
    -n / 2 * log(2 * pi) - sum(log(diag(R))) - sum(z^2) / 2
}
ini <- function(x) as.numeric(sprintf("%.7g", x))

fixed <- fit(list(prec = list(initial = log(1 / 4), fixed = TRUE)))
fixed$exact <- exact(1 / 4, exp(log_prec))
fixed$exact_ini <- exact(exp(ini(log(1 / 4))), exp(ini(log_prec)))
write_golden("gaussian_large_precision",
             inputs = list(y = y, log_prec = log_prec, prec_intercept = prec_intercept),
             output = list(fixed = fixed, free = fit(list())),
             description = paste("iid effects observed through a Gaussian likelihood of fixed precision e^18,",
                                 "data of about 30: the iid precision fixed (with the exact log marginal",
                                 "likelihood) and free"))
