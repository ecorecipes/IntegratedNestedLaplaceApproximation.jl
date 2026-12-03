## Links of M16 and the bgev covariates. Goldens:
## * link_maps: R's own link functions, inla.link.sn (through sn::psn and
##   sn::qsn), inla.link.gevit and inla.link.cgevit, and the skew-normal CDF
##   with tail values by integrate();
## * link_<name>: inla() fits with the sslogit, powerlogit, sn, gevit, cgevit
##   and loga links (binomial; loga also beta), hyperparameters estimated as
##   R-INLA does by default;
## * link_bgev_covariates: bgev with spread and tail covariates
##   (inla.mdata(y, X_spread, X_tail)).
## Inputs are exact in R-INLA's 7-digit files (covariates to 4 decimals,
## continuous responses to 6 significant digits).
##
## Run all, or only those named on the command line:
##   Rscript test/reference/R/links_m16.R maps sn
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(sn))
## sslogit is "disabled" in inla.models(); this enables it.
assign("enable.model.link.sslogit", TRUE, envir = inla.get.inlaEnv())

covariates <- function(seed, n = 100) {
    set.seed(seed)
    data.frame(x = round(rnorm(n), 4), g = rep(1:5, length.out = n))
}

## The standardised skew-normal (mean 0, variance 1) with shape a.
sn_standard <- function(a) {
    delta <- a / sqrt(1 + a^2)
    omega <- 1 / sqrt(1 - 2 * delta^2 / pi)
    list(xi = -omega * delta * sqrt(2 / pi), omega = omega, alpha = a,
         skew = (4 - pi) / 2 * (delta * sqrt(2 / pi))^3 / (1 - 2 * delta^2 / pi)^(3 / 2))
}

link_golden <- function(name, formula, d, control.link, description, family = "binomial", ...) {
    r <- golden_inla(formula, family = family, data = d, control.family = list(control.link = control.link), ...)
    write_golden(paste0("link_", name),
                 inputs = list(data = as.list(d), formula = deparse(formula), family = family,
                               control_link = control.link),
                 output = golden_extract(r), description = description)
}

models <- list()

## Link maps.
models$maps <- function() {
    ## The skew-normal CDF of SN(0, 1, a): sn::psn, and both tails by integrate().
    cdf <- expand.grid(z = c(-6, -3, -1.5, -0.5, 0, 0.4, 1.2, 2.5, 5), a = c(-3, 0.7, 2.5, 12))
    tail <- function(z, a, lower) {
        f <- function(t) 2 * dnorm(t) * pnorm(a * t)
        if (lower) integrate(f, -Inf, z, rel.tol = 1e-13, abs.tol = 0)$value
        else integrate(f, z, Inf, rel.tol = 1e-13, abs.tol = 0)$value
    }
    cdf$psn <- mapply(function(z, a) sn::psn(z, 0, 1, a), cdf$z, cdf$a)
    cdf$lower <- mapply(tail, cdf$z, cdf$a, TRUE)
    cdf$upper <- mapply(tail, cdf$z, cdf$a, FALSE)
    ## inla.link.sn with the shape given: p = F(x + F^-1(p0)) and back.
    sn <- expand.grid(x = c(-2.5, -1, -0.3, 0, 0.8, 2), p0 = c(0.25, 0.6), a = c(-3, 0.7, 2.5, 12))
    sn$skew <- sapply(sn$a, function(a) sn_standard(a)$skew)
    sn$inverse <- mapply(function(x, p0, a) inla.link.sn(x, intercept = p0, a = a, inverse = TRUE), sn$x, sn$p0, sn$a)
    sn$p <- round(pmin(pmax(sn$inverse, 0.001), 0.999), 6)
    sn$link <- mapply(function(p, p0, a) inla.link.sn(p, intercept = p0, a = a), sn$p, sn$p0, sn$a)
    ## qsn at a tighter tolerance than inla.link.sn's (1e-8)
    sn$intercept <- mapply(function(p0, a) {
        s <- sn_standard(a)
        sn::qsn(p0, s$xi, s$omega, a, tol = 1e-12)
    }, sn$p0, sn$a)
    ## gevit and cgevit (median 0, interquartile range 1, no intercept).
    gev <- expand.grid(x = c(-1.5, -0.6, 0, 0.3, 1, 2.5), tail = c(-0.3, -0.1, 0.05, 0.2, 0.45))
    gev$gevit <- mapply(function(x, t) inla.link.gevit(x, tail = t, inverse = TRUE), gev$x, gev$tail)
    gev$cgevit <- mapply(function(x, t) inla.link.cgevit(x, tail = t, inverse = TRUE), gev$x, gev$tail)
    gev$p <- round(pmin(pmax(gev$gevit, 0.001), 0.999), 6)
    gev$gevit_link <- mapply(function(p, t) inla.link.gevit(p, tail = t), gev$p, gev$tail)
    write_golden("link_maps", inputs = list(), output = list(sn_cdf = as.list(cdf), sn_link = as.list(sn),
                                                             gev = as.list(gev)),
                 description = "R-INLA's inla.link.sn, inla.link.gevit and inla.link.cgevit, and the skew-normal CDF")
}

## sslogit: p = sens * plogis(eta) + (1 - spec) * (1 - plogis(eta)).
models$sslogit <- function() {
    d <- covariates(1601)
    d$Ntrials <- sample(10:20, nrow(d), replace = TRUE)
    prob <- plogis(-0.3 + 1.2 * d$x)
    d$y <- rbinom(nrow(d), d$Ntrials, 0.9 * prob + 0.15 * (1 - prob))
    link_golden("sslogit", y ~ 1 + x, d, list(model = "sslogit"),
                "binomial with the sslogit link (sensitivity and specificity estimated)", Ntrials = Ntrials)
}

## powerlogit: p = plogis(x0 + s * eta)^power, the link's intercept in place of the model's.
powerlogit_p <- function(eta, power, p0) {
    s <- sqrt(trigamma(power) + pi^2 / 6)
    x0 <- if (is.na(p0)) digamma(power) - digamma(1) else -log(p0^(-1 / power) - 1)
    plogis(x0 + s * eta)^power
}
models$powerlogit <- function() {
    d <- covariates(1602)
    d$Ntrials <- sample(10:20, nrow(d), replace = TRUE)
    d$y <- rbinom(nrow(d), d$Ntrials, powerlogit_p(0.8 * d$x, 0.5, 0.3))
    link_golden("powerlogit", y ~ -1 + x, d, list(model = "powerlogit"),
                "binomial with the powerlogit link (power and intercept estimated)", Ntrials = Ntrials)
}
## Without the link's intercept (initial = Inf, which fixes it). The iid term
## is needed: R-INLA's parser does not extend its theta_map_arg array for the
## power (inla-parse.c, LINK_POWER_LOGIT), so the inla program crashes when
## the power is the only hyperparameter so far and the intercept is fixed.
models$powerlogit_nointercept <- function() {
    d <- covariates(1603)
    d$Ntrials <- sample(10:20, nrow(d), replace = TRUE)
    eff <- c(-0.3, 0.2, 0.1, -0.1, 0.25)
    d$y <- rbinom(nrow(d), d$Ntrials, powerlogit_p(-0.4 + 0.8 * d$x + eff[d$g], 2, NA))
    link_golden("powerlogit_nointercept", y ~ 1 + x + f(g, model = "iid"), d,
                list(model = "powerlogit", hyper = list(intercept = list(initial = Inf))),
                "binomial with the powerlogit link without its intercept (power estimated) and an iid group effect",
                Ntrials = Ntrials)
}

## sn: the standardised skew-normal CDF with skewness 0.6, p0 = 0.4.
models$sn <- function() {
    d <- covariates(1604)
    d$Ntrials <- sample(10:20, nrow(d), replace = TRUE)
    a <- uniroot(function(a) sn_standard(a)$skew - 0.6, c(0, 25), tol = 1e-12)$root
    p <- inla.link.sn(0.8 * d$x, intercept = 0.4, a = a, inverse = TRUE)
    d$y <- rbinom(nrow(d), d$Ntrials, p)
    link_golden("sn", y ~ -1 + x, d, list(model = "sn"),
                "binomial with the sn link (skewness and intercept estimated)", Ntrials = Ntrials)
}

## gevit and cgevit, p0 = 0.3 and 0.6.
gev_p <- function(eta, tail, p0, complement = FALSE) {
    if (complement) {
        1 - inla.link.gevit(eta + inla.link.gevit(1 - p0, tail = tail), tail = tail, inverse = TRUE)
    } else {
        inla.link.gevit(eta + inla.link.gevit(p0, tail = tail), tail = tail, inverse = TRUE)
    }
}
models$gevit <- function() {
    d <- covariates(1605)
    d$Ntrials <- sample(10:20, nrow(d), replace = TRUE)
    d$y <- rbinom(nrow(d), d$Ntrials, gev_p(0.8 * d$x, 0.2, 0.3))
    link_golden("gevit", y ~ -1 + x, d, list(model = "gevit"),
                "binomial with the gevit link (tail and intercept estimated)", Ntrials = Ntrials)
}
models$cgevit <- function() {
    d <- covariates(1606)
    d$Ntrials <- sample(10:20, nrow(d), replace = TRUE)
    d$y <- rbinom(nrow(d), d$Ntrials, gev_p(-0.8 * d$x, 0.15, 0.6, complement = TRUE))
    link_golden("cgevit", y ~ -1 + x, d, list(model = "cgevit"),
                "binomial with the cgevit link (tail and intercept estimated)", Ntrials = Ntrials)
}

## loga: log(p / (1 - p)^a) = eta, a = 0.5 (binomial with an iid effect) and
## a = 0.7 (beta).
loga_p <- function(eta, a) sapply(eta, function(e)
    uniroot(function(p) log(p) - a * log1p(-p) - e, c(1e-12, 1 - 1e-12), tol = 1e-14)$root)
models$loga <- function() {
    d <- covariates(1607)
    d$Ntrials <- sample(10:20, nrow(d), replace = TRUE)
    eff <- c(-0.3, 0.2, 0.1, -0.1, 0.25)
    d$y <- rbinom(nrow(d), d$Ntrials, loga_p(-0.5 + 0.6 * d$x + eff[d$g], 0.5))
    link_golden("loga", y ~ 1 + x + f(g, model = "iid"), d, list(model = "loga", a = 0.5),
                "binomial with the loga link (a = 0.5) and an iid group effect", Ntrials = Ntrials)
}
models$beta_loga <- function() {
    d <- covariates(1608)
    mu <- loga_p(-0.4 + 0.5 * d$x, 0.7)
    d$y <- pmin(pmax(signif(rbeta(nrow(d), 8 * mu, 8 * (1 - mu)), 6), 1e-6), 1 - 1e-6)
    link_golden("beta_loga", y ~ 1 + x, d, list(model = "loga", a = 0.7),
                "beta with the loga link (a = 0.7)", family = "beta")
}

## bgev with two spread covariates and one tail covariate: log spread and
## the internal tail are linear in them, with normal priors (precision 300)
## on the coefficients.
models$bgev_covariates <- function() {
    d <- covariates(1609, n = 120)
    m <- nrow(d)
    d$s1 <- round(rnorm(m, sd = 0.5), 4)
    d$s2 <- round(runif(m, -1, 1), 4)
    d$t1 <- round(runif(m, -1, 1), 4)
    sigma <- 0.5 * exp(0.3 * d$s1 - 0.2 * d$s2)
    xi <- 0.15 + 0.05 * d$t1
    mu <- 1 + 0.4 * d$x
    d$y <- signif(mu + sigma * ((-log(runif(m)))^(-xi) - 1) / xi, 6)
    Y <- inla.mdata(d$y, cbind(d$s1, d$s2), d$t1)
    r <- golden_inla(Y ~ 1 + x, family = "bgev", data = list(Y = Y, x = d$x))
    write_golden("link_bgev_covariates",
                 inputs = list(data = as.list(d), formula = "inla.mdata(y, cbind(s1, s2), t1) ~ 1 + x", family = "bgev"),
                 output = golden_extract(r), description = "bgev with spread covariates s1, s2 and tail covariate t1")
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
