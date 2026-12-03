## PIT values of R-INLA's families whose distribution functions it takes
## from GSL or Rmath (the m < 0 branches of the loglikelihood_* functions in
## inla-likelihood.c): count, binomial, Student-t and beta families, each
## fitted to simulated data with y ~ 1 + x (an inla.mdata response for
## cenpoisson2, tpoisson and binomialmix) and the CPO/PIT values and
## configurations stored. One golden file per model, named pit_<name>.
##
## Run all models, or only those named on the command line:
##   Rscript test/reference/R/compat_pit.R binomial t
source(file.path("test", "reference", "R", "golden_io.R"))

n <- 50
covariates <- function(seed) {
    set.seed(seed)
    data.frame(x = round(rnorm(n), 4))
}

pit_golden <- function(name, family, d, description, formula = y ~ 1 + x, data = d, ...) {
    r <- golden_inla(formula, family = family, data = data, control.compute = list(cpo = TRUE), ...)
    write_golden(paste0("pit_", name),
                 inputs = list(data = as.list(d), formula = paste(deparse(formula), collapse = ""), family = family),
                 output = golden_extract(r), description = description)
}

## Counts with exposure E, mean E exp(0.5 + 0.5 x).
counts <- function(seed) {
    d <- covariates(seed)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$mu <- d$E * exp(0.5 + 0.5 * d$x)
    d
}
positive <- function(draw) repeat { k <- draw(); if (k > 0) return(k) }
## Binomial counts with Ntrials, success probability plogis(-0.3 + 0.8 x).
trials <- function(seed) {
    d <- covariates(seed)
    d$Ntrials <- sample(5:15, n, replace = TRUE)
    d$p <- plogis(-0.3 + 0.8 * d$x)
    d
}

models <- list()

models$binomial <- function() {
    d <- trials(601)
    d$y <- rbinom(n, d$Ntrials, d$p)
    pit_golden("binomial", "binomial", d[c("x", "y", "Ntrials")], "binomial", Ntrials = Ntrials)
}
models$xbinomial <- function() {
    d <- trials(602)
    d$y <- rbinom(n, d$Ntrials, d$p)
    pit_golden("xbinomial", "xbinomial", d[c("x", "y", "Ntrials")], "xbinomial with integer data", Ntrials = Ntrials)
}
models$cbinomial <- function() {
    d <- covariates(603)
    d$k <- sample(3:10, n, replace = TRUE)
    d$m <- sample(1:5, n, replace = TRUE)
    d$y <- rbinom(n, d$k, 1 - (1 - plogis(-1 + 0.6 * d$x))^d$m)
    pit_golden("cbinomial", "cbinomial", d, "clustered binomial, Ntrials = cbind(k, m)", Ntrials = cbind(d$k, d$m))
}
models$nbinomial <- function() {
    d <- counts(604)
    d$y <- rnbinom(n, size = 3, mu = d$mu)
    pit_golden("nbinomial", "nbinomial", d[c("x", "y", "E")], "negative binomial with E", E = E)
}
models$nbinomial2 <- function() {
    d <- trials(605)
    d$y <- rnbinom(n, size = d$Ntrials, prob = d$p)
    pit_golden("nbinomial2", "nbinomial2", d[c("x", "y", "Ntrials")], "nbinomial2: failures before Ntrials successes",
               Ntrials = Ntrials)
}
models$t <- function() {
    d <- covariates(606)
    d$y <- signif(1 + 0.5 * d$x + 0.5 * rt(n, df = 5), 6)
    pit_golden("t", "t", d, "Student-t")
}
models$stochvolt <- function() {
    d <- covariates(607)
    d$y <- signif(exp((0.2 + 0.4 * d$x) / 2) * rt(n, df = 6) / sqrt(6 / 4), 6)
    pit_golden("stochvolt", "stochvolt", d, "stochvol.t with log-variance 0.2 + 0.4 x")
}

## Zero-inflated counts: types 0 (hurdle) and 1 with zero probability 0.3,
## type 2 with zero probability 1 - (mu/(1 + mu))^2 (binomial: 1 - p^2).
models$zeroinflatedpoisson0 <- function() {
    d <- counts(611)
    d$y <- ifelse(runif(n) < 0.3, 0, sapply(d$mu, function(m) positive(function() rpois(1, m))))
    pit_golden("zeroinflatedpoisson0", "zeroinflatedpoisson0", d[c("x", "y", "E")], "zero-inflated Poisson type 0", E = E)
}
models$zeroinflatedpoisson1 <- function() {
    d <- counts(612)
    d$y <- ifelse(runif(n) < 0.3, 0, rpois(n, d$mu))
    pit_golden("zeroinflatedpoisson1", "zeroinflatedpoisson1", d[c("x", "y", "E")], "zero-inflated Poisson type 1", E = E)
}
models$zeroinflatedpoisson2 <- function() {
    d <- counts(613)
    d$y <- ifelse(runif(n) < 1 - (d$mu / (1 + d$mu))^2, 0, rpois(n, d$mu))
    pit_golden("zeroinflatedpoisson2", "zeroinflatedpoisson2", d[c("x", "y", "E")], "zero-inflated Poisson type 2", E = E)
}
models$zeroinflatedbinomial0 <- function() {
    d <- trials(614)
    d$y <- ifelse(runif(n) < 0.3, 0, mapply(function(k, p) positive(function() rbinom(1, k, p)), d$Ntrials, d$p))
    pit_golden("zeroinflatedbinomial0", "zeroinflatedbinomial0", d[c("x", "y", "Ntrials")], "zero-inflated binomial type 0",
               Ntrials = Ntrials)
}
models$zeroinflatedbinomial1 <- function() {
    d <- trials(615)
    d$y <- ifelse(runif(n) < 0.3, 0, rbinom(n, d$Ntrials, d$p))
    pit_golden("zeroinflatedbinomial1", "zeroinflatedbinomial1", d[c("x", "y", "Ntrials")], "zero-inflated binomial type 1",
               Ntrials = Ntrials)
}
models$zeroinflatedbinomial2 <- function() {
    d <- trials(616)
    d$y <- ifelse(runif(n) < 1 - d$p^2, 0, rbinom(n, d$Ntrials, d$p))
    pit_golden("zeroinflatedbinomial2", "zeroinflatedbinomial2", d[c("x", "y", "Ntrials")], "zero-inflated binomial type 2",
               Ntrials = Ntrials)
}
models$zeroinflatednbinomial0 <- function() {
    d <- counts(617)
    d$y <- ifelse(runif(n) < 0.3, 0, sapply(d$mu, function(m) positive(function() rnbinom(1, size = 3, mu = m))))
    pit_golden("zeroinflatednbinomial0", "zeroinflatednbinomial0", d[c("x", "y", "E")],
               "zero-inflated negative binomial type 0", E = E)
}
models$zeroinflatednbinomial1 <- function() {
    d <- counts(618)
    d$y <- ifelse(runif(n) < 0.3, 0, rnbinom(n, size = 3, mu = d$mu))
    pit_golden("zeroinflatednbinomial1", "zeroinflatednbinomial1", d[c("x", "y", "E")],
               "zero-inflated negative binomial type 1", E = E)
}
models$zeroinflatednbinomial2 <- function() {
    d <- counts(619)
    d$y <- ifelse(runif(n) < 1 - (d$mu / (1 + d$mu))^2, 0, rnbinom(n, size = 3, mu = d$mu))
    pit_golden("zeroinflatednbinomial2", "zeroinflatednbinomial2", d[c("x", "y", "E")],
               "zero-inflated negative binomial type 2", E = E)
}

## Positive counts: the zero-truncated Poisson, and its version inflated at 1.
models$nzpoisson <- function() {
    d <- counts(621)
    d$y <- sapply(d$mu, function(m) positive(function() rpois(1, m)))
    pit_golden("nzpoisson", "nzpoisson", d[c("x", "y", "E")], "zero-truncated Poisson", E = E)
}
models$poisson_special1 <- function() {
    d <- counts(622)
    d$y <- ifelse(runif(n) < 0.3, 1, sapply(d$mu, function(m) positive(function() rpois(1, m))))
    pit_golden("poisson_special1", "poisson.special1", d[c("x", "y", "E")], "zero-truncated Poisson inflated at 1", E = E)
}

## Beta (logit), and censored within 0.05 of 0 and 1 (beta.censor.value);
## Rmath's pbeta.
beta_data <- function(seed, censor = 0) {
    d <- covariates(seed)
    mu <- plogis(0.2 + 0.8 * d$x)
    y <- pmin(pmax(rbeta(n, 4 * mu, 4 * (1 - mu)), 1e-4), 1 - 1e-4)
    if (censor > 0) y <- ifelse(y < censor, 0, ifelse(y > 1 - censor, 1, y))
    d$y <- signif(y, 6)
    d
}
models$beta <- function() pit_golden("beta", "beta", beta_data(631), "beta (logit)")
models$beta_censor <- function() {
    pit_golden("beta_censor", "beta", beta_data(632, 0.05), "beta with beta.censor.value = 0.05",
               control.family = list(beta.censor.value = 0.05))
}

## Censored Poisson: counts in [2, 4] censored (cenpoisson.I), per-observation
## intervals (cenpoisson2: low < 0 uncensored, high < 0 infinite), and the
## zero-inflated versions of types 0 (hurdle) and 1 with zero probability 0.2.
models$cenpoisson <- function() {
    d <- counts(641)
    d$y <- rpois(n, d$mu)
    pit_golden("cenpoisson", "cenpoisson", d[c("x", "y", "E")], "cenpoisson, counts in [2, 4] censored", E = E,
               control.family = list(cenpoisson.I = c(2, 4)))
}
models$cenpoisson2 <- function() {
    d <- counts(642)
    d$y <- rpois(n, d$mu)
    kind <- rep(1:4, length.out = n)
    d$low <- ifelse(kind == 1, -1, ifelse(kind == 2, pmax(d$y - 1, 0), ifelse(kind == 3, d$y, 0)))
    d$high <- ifelse(kind == 1, -1, ifelse(kind == 2, d$y + 1, ifelse(kind == 3, -1, d$y + 2)))
    Y <- inla.mdata(cbind(d$y, d$low, d$high))
    pit_golden("cenpoisson2", "cenpoisson2", d[c("x", "y", "E", "low", "high")],
               "cenpoisson2 with per-observation intervals", formula = Y ~ 1 + x, data = list(Y = Y, x = d$x),
               E = d$E)
}
models$zeroinflatedcenpoisson0 <- function() {
    d <- counts(643)
    d$y <- ifelse(runif(n) < 0.2, 0, sapply(d$mu, function(m) positive(function() rpois(1, m))))
    pit_golden("zeroinflatedcenpoisson0", "zeroinflatedcenpoisson0", d[c("x", "y", "E")],
               "zero-inflated censored Poisson type 0, [2, 4] censored", E = E,
               control.family = list(cenpoisson.I = c(2, 4)))
}
models$zeroinflatedcenpoisson1 <- function() {
    d <- counts(644)
    d$y <- ifelse(runif(n) < 0.2, 0, rpois(n, d$mu))
    pit_golden("zeroinflatedcenpoisson1", "zeroinflatedcenpoisson1", d[c("x", "y", "E")],
               "zero-inflated censored Poisson type 1, [2, 4] censored", E = E,
               control.family = list(cenpoisson.I = c(2, 4)))
}

## Thinned Poisson: mean q E exp(eta), q = 1 for event 1 and plogis(off +
## beta1 + beta2 z) otherwise.
models$tpoisson <- function() {
    d <- counts(645)
    d$off <- round(rnorm(n, sd = 0.3), 4)
    d$z <- round(rnorm(n), 4)
    d$event <- sample(c(1, 0), n, prob = c(0.6, 0.4), replace = TRUE)
    prob <- ifelse(d$event == 1, 1, plogis(d$off + 0.5 + 0.6 * d$z))
    d$y <- rpois(n, prob * d$mu)
    Y <- inla.mdata(d$y, d$E, d$event, d$off, 1, d$z)
    pit_golden("tpoisson", "tpoisson", d[c("x", "y", "E", "event", "off", "z")], "thinned Poisson",
               formula = Y ~ 1 + x, data = list(Y = Y, x = d$x),
               control.family = list(hyper = list(beta1 = list(param = c(0, 1)), beta2 = list(param = c(0, 1)))))
}

## Zero-inflated negative binomial type 1 with two strata: the zero
## probability (strata2) or the size (strata3) by stratum.
models$zeroinflatednbinomial1strata2 <- function() {
    d <- counts(646)
    d$strata <- rep(1:2, length.out = n)
    d$y <- ifelse(runif(n) < c(0.1, 0.4)[d$strata], 0, rnbinom(n, size = 5, mu = d$mu))
    pit_golden("zeroinflatednbinomial1strata2", "zeroinflatednbinomial1strata2", d[c("x", "y", "E", "strata")],
               "zero-inflated nbinomial type 1, zero-probability by stratum", E = E, strata = strata)
}
models$zeroinflatednbinomial1strata3 <- function() {
    d <- counts(647)
    d$strata <- rep(1:2, length.out = n)
    d$y <- ifelse(runif(n) < 0.2, 0, rnbinom(n, size = c(2, 10)[d$strata], mu = d$mu))
    pit_golden("zeroinflatednbinomial1strata3", "zeroinflatednbinomial1strata3", d[c("x", "y", "E", "strata")],
               "zero-inflated nbinomial type 1, size by stratum", E = E, strata = strata)
}

## binomialmix with m = 1: p = w1 p1 + w2 p2 + (1 - w1 - w2) p3.
models$binomialmix <- function() {
    d <- trials(648)
    Z <- matrix(round(rnorm(n * 5), 4), n, 5)
    W <- cbind(round(runif(n, 0, 0.25), 4), round(runif(n, 0, 0.25), 4))
    p1 <- plogis(0.1 * Z[, 1] + 0.05 * Z[, 3])
    p2 <- plogis(-0.1 * Z[, 2] + 0.05 * Z[, 4])
    d$y <- rbinom(n, d$Ntrials, W[, 1] * p1 + W[, 2] * p2 + (1 - W[, 1] - W[, 2]) * plogis(-0.3 + 0.8 * d$x + 0.05 * Z[, 5]))
    for (j in 1:5) d[[paste0("z", j)]] <- Z[, j]
    d$w1 <- W[, 1]
    d$w2 <- W[, 2]
    Y <- cbind(d$y, d$Ntrials)
    pit_golden("binomialmix", "binomialmix", d[c("x", "y", "Ntrials", paste0("z", 1:5), "w1", "w2")],
               "binomialmix with m = 1 (5 covariates, 2 weights)", formula = inla.mdata(Y, Z, W) ~ 1 + x,
               data = list(Y = Y, Z = Z, W = W, x = d$x))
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
