## R-INLA's remaining likelihood families: egp, fmri and fmrisurv,
## binomialmix, zeroninflatedbinomial2, fl, iidlogitbeta and loggammafrailty
## (as second likelihoods of joint models), and control.mix (gaussian,
## loggamma and mloggamma). One golden file per model, named family_<name>,
## each with DIC, WAIC, CPO/PIT and deviance residuals. Inputs are exact in
## R-INLA's 7-digit files (covariates to 4 decimals, continuous responses to
## 6 significant digits).
##
## Run all models, or only those named on the command line:
##   Rscript test/reference/R/likelihood_families_gaps.R egp fmri
source(file.path("test", "reference", "R", "golden_io.R"))

criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE, residuals = TRUE)

covariates <- function(seed, n = 80) {
    set.seed(seed)
    data.frame(x = round(rnorm(n), 4), g = rep(1:5, length.out = n))
}

## A golden of a model with data columns in `d` (and possibly a response
## object, given in `data`): `inputs` keeps the columns, the family and any
## `settings` the Julia model needs.
family_golden <- function(name, formula, family, d, description, data = d, settings = list(), ...) {
    r <- golden_inla(formula, family = family, data = data, control.compute = criteria, ...)
    write_golden(paste0("family_", name),
                 inputs = list(data = as.list(d), formula = paste(deparse(formula), collapse = ""), family = family,
                               settings = settings),
                 output = golden_extract(r), description = description)
}

models <- list()

## ---------------------------------------------------------------------------
## egp: eta the log of the alpha-quantile; y drawn by inverting the CDF.

egp_data <- function(seed, xi, kappa, alpha, n = 80) {
    d <- covariates(seed, n)
    a <- (1 - alpha^(1 / kappa))^(-xi) - 1
    sigma <- xi * exp(0.5 + 0.4 * d$x) / a
    d$y <- signif(-(sigma / xi) * (1 - (1 - runif(n)^(1 / kappa))^(-xi)), 6)
    d
}

models$egp <- function() {
    d <- egp_data(2401, xi = 0.2, kappa = 1.2, alpha = 0.75)
    family_golden("egp", y ~ 1 + x, "egp", d, "egp, tail 0.2, eta the log 0.75-quantile, R-INLA's default priors",
                  settings = list(quantile = 0.75), control.family = list(control.link = list(quantile = 0.75)))
}

## A negative tail: the support ends at -sigma/xi, where R-INLA continues the
## log-likelihood by a quadratic.
models$egp_negative <- function() {
    d <- egp_data(2402, xi = -0.2, kappa = 0.9, alpha = 0.5)
    family_golden("egp_negative", y ~ 1 + x, "egp", d,
                  "egp, tail -0.2 (bounded support), eta the log median, R-INLA's default priors",
                  settings = list(quantile = 0.5), control.family = list(control.link = list(quantile = 0.5)))
}

## ---------------------------------------------------------------------------
## fmri: y = |X| for X normal in dof dimensions with mean norm exp(eta) and
## precision prec * scale per component.

fmri_y <- function(n, dof, prec, lambda) signif(sqrt(rchisq(n, df = dof, ncp = prec * lambda^2) / prec), 6)

models$fmri <- function() {
    d <- covariates(2403)
    n <- nrow(d)
    d$s <- round(runif(n, 0.5, 1.5), 4)
    d$y <- fmri_y(n, 2, 3 * d$s, exp(1 + 0.3 * d$x))
    family_golden("fmri", y ~ 1 + x, "fmri", d, "fmri with 2 degrees of freedom (Rician) and a precision scale",
                  scale = s, settings = list(dof = 2), control.family = list(hyper = list(dof = list(initial = 2))))
}

models$fmrisurv <- function() {
    d <- covariates(2404)
    n <- nrow(d)
    time <- fmri_y(n, 4, 2, exp(0.8 + 0.3 * d$x))
    censor <- signif(runif(n, 0.5, 6), 6)
    d$event <- as.numeric(time <= censor)
    d$time <- ifelse(d$event == 1, time, censor)
    resp <- inla.surv(d$time, d$event)
    family_golden("fmrisurv", resp ~ 1 + x, "fmrisurv", d, "fmrisurv, 4 degrees of freedom, right censoring",
                  data = list(resp = resp, x = d$x))
}

## ---------------------------------------------------------------------------
## binomialmix with m = 1: p = w1 p1 + w2 p2 + (1 - w1 - w2) p3.

models$binomialmix <- function() {
    d <- covariates(2405, n = 100)
    n <- nrow(d)
    m <- 1
    Z <- matrix(round(rnorm(n * (2 * m + 3)), 4), n, 2 * m + 3)
    W <- cbind(round(runif(n, 0, 0.25), 4), round(runif(n, 0, 0.25), 4))
    beta <- c(0.1, -0.1, 0.05)
    p1 <- plogis(beta[1] * Z[, 1] + beta[3] * Z[, 3])
    p2 <- plogis(beta[2] * Z[, 2] + beta[3] * Z[, 4])
    p3 <- plogis(0.3 + 0.6 * d$x + beta[3] * Z[, 5])
    d$Ntrials <- sample(5:10, n, replace = TRUE)
    d$y <- rbinom(n, d$Ntrials, W[, 1] * p1 + W[, 2] * p2 + (1 - W[, 1] - W[, 2]) * p3)
    for (j in seq_len(ncol(Z))) d[[paste0("z", j)]] <- Z[, j]
    d$w1 <- W[, 1]
    d$w2 <- W[, 2]
    Y <- cbind(d$y, d$Ntrials)
    family_golden("binomialmix", inla.mdata(Y, Z, W) ~ 1 + x, "binomialmix", d,
                  "binomialmix with m = 1 (5 covariates, 2 weights), R-INLA's default priors",
                  data = list(Y = Y, Z = Z, W = W, x = d$x), settings = list(covariates = m))
}

## ---------------------------------------------------------------------------
## zeroninflatedbinomial2: R-INLA's (unnormalised) density.

models$zeroninflatedbinomial2 <- function() {
    d <- covariates(2406, n = 100)
    n <- nrow(d)
    d$Ntrials <- sample(3:8, n, replace = TRUE)
    p <- plogis(0.2 + 0.6 * d$x)
    d$y <- ifelse(runif(n) < 0.15, 0, ifelse(runif(n) < 0.15, d$Ntrials, rbinom(n, d$Ntrials, p)))
    family_golden("zeroninflatedbinomial2", y ~ 1 + x, "zeroninflatedbinomial2", d,
                  "zeroninflatedbinomial2, R-INLA's default priors", Ntrials = Ntrials)
}

## ---------------------------------------------------------------------------
## fl: Poisson terms, Gaussian terms and Poisson terms with the log((exp(c9
## eta) - 1)/eta) term, sharing a linear predictor; rows of the last kind
## carry an offset so that eta is not 0 at R-INLA's starting point, where
## its term is infinite.

models$fl <- function() {
    d <- covariates(2407, n = 90)
    n <- nrow(d)
    kind <- rep(1:3, each = n / 3)
    eta <- 0.6 + 0.4 * d$x
    y <- ifelse(kind == 2, round(eta + rnorm(n, sd = 0.5), 4), rpois(n, exp(eta)))
    C <- matrix(0, n, 9)
    poisson <- kind != 2
    C[poisson, 1] <- -lfactorial(y[poisson])
    C[poisson, 2] <- y[poisson]
    C[poisson, 5] <- 1
    C[poisson, 7] <- 1
    C[!poisson, 1] <- 0.5 * log(4 / (2 * pi))
    C[!poisson, 3] <- 4
    C[!poisson, 4] <- y[!poisson]
    C[kind == 3, 8] <- 0.3
    C[kind == 3, 9] <- 0.8
    for (j in 1:9) d[[paste0("c", j)]] <- C[, j]
    d$off <- ifelse(kind == 3, 0.05, 0)
    family_golden("fl", inla.mdata(C) ~ 1 + x, "fl", d,
                  "fl with Poisson, Gaussian and Poisson-plus-log((exp(0.8 eta) - 1)/eta) terms, offset 0.05",
                  data = list(C = C, x = d$x, off = d$off), offset = off)
}

## ---------------------------------------------------------------------------
## Densities of the linear predictor, as second likelihoods: the effect u
## has a nearly flat iid prior and the density of the second block.

joint_effect <- list(prec = list(initial = -10, fixed = TRUE))

## A binomial with a covariate and a logit-beta effect.
models$iidlogitbeta <- function() {
    d <- covariates(2408, n = 60)
    n <- nrow(d)
    d$Ntrials <- sample(3:8, n, replace = TRUE)
    d$y <- rbinom(n, d$Ntrials, plogis(0.5 * d$x + qlogis(rbeta(n, 2, 3))))
    Y <- matrix(NA, 2 * n, 2)
    Y[1:n, 1] <- d$y
    Y[n + 1:n, 2] <- 0
    data <- list(Y = Y, xx = c(d$x, rep(NA, n)), u = c(1:n, 1:n), N = c(d$Ntrials, rep(NA, n)))
    family_golden("iidlogitbeta", Y ~ -1 + xx + f(u, model = "iid", hyper = joint_effect),
                  c("binomial", "iidlogitbeta"), d,
                  "binomial counts with an iid logit-beta effect (iidlogitbeta as the second likelihood)",
                  data = data, Ntrials = N)
}

## A Poisson with a log-gamma frailty: a negative binomial.
models$loggammafrailty <- function() {
    d <- covariates(2409, n = 60)
    n <- nrow(d)
    d$y <- rnbinom(n, mu = exp(1 + 0.4 * d$x), size = 3)
    Y <- matrix(NA, 2 * n, 2)
    Y[1:n, 1] <- d$y
    Y[n + 1:n, 2] <- 0
    data <- list(Y = Y, int = c(rep(1, n), rep(NA, n)), xx = c(d$x, rep(NA, n)), u = c(1:n, 1:n))
    family_golden("loggammafrailty", Y ~ -1 + int + xx + f(u, model = "iid", hyper = joint_effect),
                  c("poisson", "loggammafrailty"), d,
                  "Poisson counts with an iid log-gamma frailty (loggammafrailty as the second likelihood)",
                  data = data)
}

## ---------------------------------------------------------------------------
## control.mix. R-INLA's Gaussian mixture crashes with its default (Simpson)
## integrator, so it is run with integrator = "quadrature".

models$mix_loggamma <- function() {
    d <- covariates(2410)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 1.5), 4)
    d$y <- rnbinom(n, mu = d$E * exp(0.8 + 0.4 * d$x), size = 4)
    family_golden("mix_loggamma", y ~ 1 + x, "poisson", d, "Poisson with a log-gamma mixture (Simpson, 101 points)",
                  E = E, settings = list(model = "loggamma"),
                  control.family = list(control.mix = list(model = "loggamma")))
}

## The family's precision, then the mixture's.
models$mix_mloggamma <- function() {
    d <- covariates(2411)
    n <- nrow(d)
    d$y <- round(0.5 + 0.3 * d$x - log(rgamma(n, 4, 4)) + rnorm(n, sd = 0.3), 4)
    family_golden("mix_mloggamma", y ~ 1 + x, "gaussian", d,
                  "Gaussian with a minus-log-gamma mixture (Simpson, 51 points)",
                  settings = list(model = "mloggamma", npoints = 51),
                  control.family = list(control.mix = list(model = "mloggamma", npoints = 51)))
}

models$mix_gaussian <- function() {
    d <- covariates(2412)
    n <- nrow(d)
    d$Ntrials <- sample(4:10, n, replace = TRUE)
    d$y <- rbinom(n, d$Ntrials, plogis(-0.2 + 0.5 * d$x + rnorm(n, sd = 0.6)))
    family_golden("mix_gaussian", y ~ 1 + x, "binomial", d,
                  "binomial with a Gaussian mixture (Gauss-Hermite quadrature, 101 points)", Ntrials = Ntrials,
                  settings = list(model = "gaussian", integrator = "quadrature"),
                  control.family = list(control.mix = list(model = "gaussian", integrator = "quadrature")))
}

selected <- commandArgs(trailingOnly = TRUE)
if (length(selected) == 0) selected <- names(models)
unknown <- setdiff(selected, names(models))
if (length(unknown) > 0) stop("unknown models: ", paste(unknown, collapse = ", "))
for (name in selected) {
    message("== ", name)
    res <- try(models[[name]]())
    if (inherits(res, "try-error")) message("FAILED: ", name)
}
