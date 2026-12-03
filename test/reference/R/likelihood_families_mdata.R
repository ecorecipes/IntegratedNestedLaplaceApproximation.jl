## Likelihood families with vector-valued (inla.mdata) responses: the
## 0/1-inflated families with a "simple" second linear predictor (0poisson,
## 1poisson, 0binomial, 0nbinomial and their swapped S versions), the
## N-mixture models nmix and nmixnb, and occupancy. One golden file per
## model, named family_<name>, each with DIC, WAIC, CPO/PIT and deviance
## residuals. Inputs are exact in R-INLA's 7-digit files (covariates and E to
## 4 decimals).
##
## 0nbinomial and 0nbinomialS have the size as their first hyperparameter,
## then the coefficients beta1, beta2, ... (R-INLA with the fixes, fix/055-0nbinomial-hyperparameters-shifted;
## R-INLA's own has no size in R and shifts the coefficients' settings).
##
## Run all models, or only those named on the command line:
##   Rscript test/reference/R/likelihood_families_mdata.R nmix occupancy
source(file.path("test", "reference", "R", "golden_io.R"))

criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE, residuals = TRUE)

covariates <- function(seed, n = 60) {
    set.seed(seed)
    data.frame(x = round(rnorm(n), 4), z = round(rnorm(n), 4), g = rep(1:8, length.out = n))
}
group_effect <- c(-0.8, 0.5, 0.3, -0.4, 0.6, -0.2, 0.9, -0.6)

## A golden of a model with an inla.mdata response `Y` (in `data`); `inputs`
## keeps the columns of `d`, the family and any `settings` the Julia model needs.
mdata_golden <- function(name, formula, family, d, data, description, settings = list(), ...) {
    r <- golden_inla(formula, family = family, data = data, control.compute = criteria, ...)
    write_golden(paste0("family_", name),
                 inputs = list(data = as.list(d), formula = paste(deparse(formula), collapse = ""), family = family,
                               settings = settings),
                 output = golden_extract(r), description = description)
}

normal_priors <- function(...) {
    means <- c(...)
    setNames(lapply(means, function(m) list(prior = "normal", param = c(m, 1))), paste0("beta", seq_along(means)))
}

models <- list()

## ---------------------------------------------------------------------------
## 0/1-inflated counts. The response is inla.mdata(cbind(y, E or Ntrials), 1, z):
## the zero (or one) probability, or for the S versions the count, follows
## beta1 + beta2 z.

inflated_counts <- function(d, kind, swap, size = 3, group = FALSE) {
    n <- nrow(d)
    eta <- 0.4 + 0.5 * d$x + if (group) group_effect[d$g] else 0
    simple <- if (swap) 1 + 0.4 * d$z else -1.2 + 0.6 * d$z
    if (swap) {
        prob <- plogis(-1 + 0.5 * d$x)
        mean <- exp(simple)
    } else {
        prob <- plogis(simple)
        mean <- exp(eta)
    }
    inflated <- runif(n) < prob
    y <- switch(kind,
        poisson = rpois(n, d$E * mean),
        zt_poisson = {
            v <- rpois(n, d$E * mean)
            while (any(v == 0)) v[v == 0] <- rpois(sum(v == 0), (d$E * mean)[v == 0])
            v
        },
        binomial = rbinom(n, d$Ntrials, if (swap) plogis(0.3 + 0.6 * d$z) else plogis(eta)),
        nbinomial = rnbinom(n, mu = d$E * mean, size = size))
    ifelse(inflated, if (kind == "zt_poisson") 1 else 0, y)
}

models[["0poisson"]] <- function() {
    d <- covariates(2301, n = 80)
    d$E <- round(runif(nrow(d), 0.5, 1.5), 4)
    d$y <- inflated_counts(d, "poisson", FALSE, group = TRUE)
    Y <- inla.mdata(cbind(d$y, d$E), 1, d$z)
    mdata_golden("0poisson", Y ~ 1 + x + f(g, model = "iid"), "0poisson", d,
                 list(Y = Y, x = d$x, g = d$g),
                 "0poisson with an iid group effect, logit(p) = beta1 + beta2 z, R-INLA's default priors")
}

models[["0poissonS"]] <- function() {
    d <- covariates(2302, n = 80)
    d$E <- round(runif(nrow(d), 0.5, 1.5), 4)
    d$y <- inflated_counts(d, "poisson", TRUE)
    Y <- inla.mdata(cbind(d$y, d$E), 1, d$z)
    mdata_golden("0poissonS", Y ~ 1 + x, "0poissonS", d, list(Y = Y, x = d$x),
                 "0poissonS, log mean = beta1 + beta2 z with N(0, 1) priors, eta the logit zero probability",
                 settings = list(priors = c(0, 0)), control.family = list(hyper = normal_priors(0, 0)))
}

models[["1poisson"]] <- function() {
    d <- covariates(2303, n = 80)
    d$E <- round(runif(nrow(d), 0.5, 1.5), 4)
    d$y <- inflated_counts(d, "zt_poisson", FALSE)
    Y <- inla.mdata(cbind(d$y, d$E), 1, d$z)
    mdata_golden("1poisson", Y ~ 1 + x, "1poisson", d, list(Y = Y, x = d$x),
                 "1poisson, logit(p) = beta1 + beta2 z, R-INLA's default priors")
}

models[["1poissonS"]] <- function() {
    d <- covariates(2304, n = 80)
    d$E <- round(runif(nrow(d), 0.5, 1.5), 4)
    d$y <- inflated_counts(d, "zt_poisson", TRUE)
    Y <- inla.mdata(cbind(d$y, d$E), 1, d$z)
    mdata_golden("1poissonS", Y ~ 1 + x, "1poissonS", d, list(Y = Y, x = d$x),
                 "1poissonS, log mean = beta1 + beta2 z with N(0, 1) priors, eta the logit one probability",
                 settings = list(priors = c(0, 0)), control.family = list(hyper = normal_priors(0, 0)))
}

models[["0binomial"]] <- function() {
    d <- covariates(2305, n = 80)
    d$Ntrials <- sample(3:10, nrow(d), replace = TRUE)
    d$y <- inflated_counts(d, "binomial", FALSE, group = TRUE)
    Y <- inla.mdata(cbind(d$y, d$Ntrials), 1, d$z)
    mdata_golden("0binomial", Y ~ 1 + x + f(g, model = "iid"), "0binomial", d,
                 list(Y = Y, x = d$x, g = d$g),
                 "0binomial with an iid group effect, probit(p) = beta1 + beta2 z, R-INLA's default priors",
                 settings = list(link_simple = "probit"), control.family = list(link.simple = "probit"))
}

models[["0binomialS"]] <- function() {
    d <- covariates(2306, n = 80)
    d$Ntrials <- sample(3:10, nrow(d), replace = TRUE)
    d$y <- inflated_counts(d, "binomial", TRUE)
    Y <- inla.mdata(cbind(d$y, d$Ntrials), 1, d$z)
    mdata_golden("0binomialS", Y ~ 1 + x, "0binomialS", d, list(Y = Y, x = d$x),
                 "0binomialS, logit(pi) = beta1 + beta2 z with N(0, 1) priors, eta the logit zero probability",
                 settings = list(priors = c(0, 0)), control.family = list(hyper = normal_priors(0, 0)))
}

## 0nbinomial(S): the size, then the coefficients (see top).
nbinomial_hyper <- function(mean1) {
    list(size = list(prior = "pc.mgamma", param = 7, initial = 1),
         beta1 = list(prior = "normal", param = c(mean1, 1), initial = 1),
         beta2 = list(prior = "normal", param = c(0, 1), initial = 0))
}

models[["0nbinomial"]] <- function() {
    d <- covariates(2307, n = 80)
    d$E <- round(runif(nrow(d), 0.5, 1.5), 4)
    d$y <- inflated_counts(d, "nbinomial", FALSE)
    Y <- inla.mdata(cbind(d$y, d$E), 1, d$z)
    mdata_golden("0nbinomial", Y ~ 1 + x, "0nbinomial", d, list(Y = Y, x = d$x),
                 paste("0nbinomial, logit(p) = beta1 + beta2 z; size pc.mgamma(7), coefficients N(-1, 1) and",
                       "N(0, 1), initial values 1 (size and beta1) and 0"),
                 settings = list(priors = c(-1, 0), initial = c(1, 1, 0)),
                 control.family = list(hyper = nbinomial_hyper(-1)))
}

models[["0nbinomialS"]] <- function() {
    d <- covariates(2308, n = 80)
    d$E <- round(runif(nrow(d), 0.5, 1.5), 4)
    d$y <- inflated_counts(d, "nbinomial", TRUE, size = 3 * d$E)
    Y <- inla.mdata(cbind(d$y, d$E), 1, d$z)
    mdata_golden("0nbinomialS", Y ~ 1 + x, "0nbinomialS", d, list(Y = Y, x = d$x),
                 paste("0nbinomialS, variant 1 (size E exp(theta)), log mean = beta1 + beta2 z; size pc.mgamma(7),",
                       "coefficients N(0, 1), initial values 1 (size and beta1) and 0"),
                 settings = list(priors = c(0, 0), initial = c(1, 1, 0), variant = 1),
                 control.family = list(variant = 1, hyper = nbinomial_hyper(0)))
}

## ---------------------------------------------------------------------------
## N-mixtures: up to four visits per site (missing visits NA, in any column);
## log lambda = beta1 + beta2 z, logit(p) = eta.

nmix_counts <- function(d, abundance) {
    n <- nrow(d)
    Y <- matrix(NA, n, 4)
    for (i in seq_len(n)) {
        visits <- sort(sample(1:4, sample(1:4, 1)))
        Y[i, visits] <- rbinom(length(visits), abundance[i], plogis(0.3 + 0.6 * d$x[i]))
    }
    Y
}

models$nmix <- function() {
    d <- covariates(2309, n = 60)
    Y <- nmix_counts(d, rpois(nrow(d), exp(1.6 + 0.4 * d$z)))
    for (j in 1:4) d[[paste0("y", j)]] <- Y[, j]
    YY <- inla.mdata(Y, 1, d$z)
    mdata_golden("nmix", YY ~ 1 + x, "nmix", d, list(YY = YY, x = d$x),
                 "nmix, up to 4 visits, log lambda = beta1 + beta2 z, R-INLA's default priors")
}

models$nmixnb <- function() {
    d <- covariates(2310, n = 60)
    Y <- nmix_counts(d, rnbinom(nrow(d), mu = exp(1.6 + 0.4 * d$z), size = 3))
    for (j in 1:4) d[[paste0("y", j)]] <- Y[, j]
    YY <- inla.mdata(Y, 1, d$z)
    mdata_golden("nmixnb", YY ~ 1 + x, "nmixnb", d, list(YY = YY, x = d$x),
                 "nmixnb, up to 4 visits, log lambda = beta1 + beta2 z, R-INLA's default priors")
}

## ---------------------------------------------------------------------------
## Occupancy: up to four visits per site with covariates (1, w_j); the site
## is occupied with probability g^-1(eta), eta = 1 + 0.5 x. Detection is low,
## so that R-INLA's tail correction applies at sites without detections.

occupancy_data <- function(seed, link) {
    d <- covariates(seed, n = 80)
    n <- nrow(d)
    inv <- if (link == "logit") plogis else function(v) 1 - exp(-exp(v))
    occupied <- runif(n) < inv(1 + 0.5 * d$x)
    Y <- matrix(NA, n, 4)
    W <- matrix(NA, n, 4)
    for (i in seq_len(n)) {
        visits <- sort(sample(1:4, sample(2:4, 1)))
        W[i, visits] <- round(rnorm(length(visits)), 4)
        Y[i, visits] <- if (occupied[i]) rbinom(length(visits), 1, inv(-1 + 0.7 * W[i, visits])) else 0
    }
    for (j in 1:4) {
        d[[paste0("y", j)]] <- Y[, j]
        d[[paste0("w", j)]] <- W[, j]
    }
    X <- matrix(NA, n, 8)
    for (j in 1:4) {
        X[, 2 * j - 1] <- ifelse(is.na(W[, j]), NA, 1)
        X[, 2 * j] <- W[, j]
    }
    list(d = d, Y = Y, X = X)
}

models$occupancy <- function() {
    o <- occupancy_data(2311, "logit")
    YY <- inla.mdata(o$Y, o$X)
    mdata_golden("occupancy", YY ~ 1 + x, "occupancy", o$d, list(YY = YY, x = o$d$x),
                 "occupancy, up to 4 visits with covariates (1, w), R-INLA's default priors")
}

models$occupancy_cloglog <- function() {
    o <- occupancy_data(2312, "cloglog")
    YY <- inla.mdata(o$Y, o$X)
    mdata_golden("occupancy_cloglog", YY ~ 1 + x, "occupancy", o$d, list(YY = YY, x = o$d$x),
                 "occupancy with cloglog links for occupancy and detection, N(0, 1) priors",
                 settings = list(link = "cloglog", link_simple = "cloglog", priors = c(0, 0)),
                 control.family = list(control.link = list(model = "cloglog"), link.simple = "cloglog",
                                       hyper = normal_priors(0, 0)))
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
