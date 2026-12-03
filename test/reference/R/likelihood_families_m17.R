## Likelihood families of M17: R-INLA's remaining families (binomial and
## Poisson variants, further zero-inflated models, stratified models,
## continuous families, stochastic volatility and the multi-response
## "simple" models). One golden file per model, named family_<name>. Inputs
## are exact in R-INLA's 7-digit files (covariates to 4 decimals, continuous
## responses to 6 significant digits).
##
## Run all models, or only those named on the command line:
##   Rscript test/reference/R/likelihood_families_m17.R xbinomial cbinomial
source(file.path("test", "reference", "R", "golden_io.R"))

covariates <- function(seed, n = 60) {
    set.seed(seed)
    data.frame(x = round(rnorm(n), 4), g = rep(1:5, length.out = n))
}
group_effect <- c(-0.8, 0.5, 0.3, -0.4, 0.6)

## A golden from a model with data in a data frame `d` (and possibly an
## inla.mdata/inla.surv response built by the caller): `inputs` keeps the
## data columns and the family, `args` go to inla().
family_golden <- function(name, formula, family, d, description, data = d, ...) {
    r <- golden_inla(formula, family = family, data = data, ...)
    write_golden(paste0("family_", name),
                 inputs = list(data = as.list(d), formula = paste(deparse(formula), collapse = ""), family = family),
                 output = golden_extract(r), description = description)
}

models <- list()

## ---------------------------------------------------------------------------
## Binomial variants

## xbinomial: real responses and trials, probability scaled by q.
models$xbinomial <- function() {
    d <- covariates(1701)
    n <- nrow(d)
    d$Ntrials <- sample(4:12, n, replace = TRUE) + round(runif(n), 2)
    d$q <- round(runif(n, 0.6, 1), 4)
    p <- d$q * plogis(0.4 + 0.7 * d$x)
    d$y <- pmin(d$Ntrials, round(rbinom(n, floor(d$Ntrials), p) + runif(n), 2))
    family_golden("xbinomial", y ~ 1 + x, "xbinomial", d,
                  "xbinomial with real responses and trials and a probability scale", Ntrials = Ntrials, scale = q)
}

## Binomial variant 1: n trials to get y successes.
models$binomial_variant1 <- function() {
    d <- covariates(1702)
    n <- nrow(d)
    d$y <- sample(1:6, n, replace = TRUE)
    p <- plogis(0.2 + 0.6 * d$x + group_effect[d$g])
    d$Ntrials <- d$y + rnbinom(n, size = d$y, prob = p)
    family_golden("binomial_variant1", y ~ 1 + x + f(g, model = "iid"), "binomial", d,
                  "binomial variant 1 (negative binomial in Ntrials) with an iid group effect", Ntrials = Ntrials,
                  control.family = list(variant = 1))
}

## cbinomial: y ~ Binomial(k, 1 - (1 - p)^n).
models$cbinomial <- function() {
    d <- covariates(1703)
    n <- nrow(d)
    d$k <- sample(3:10, n, replace = TRUE)
    d$m <- sample(1:5, n, replace = TRUE)
    p <- plogis(-1 + 0.6 * d$x)
    d$y <- rbinom(n, d$k, 1 - (1 - p)^d$m)
    family_golden("cbinomial", y ~ 1 + x, "cbinomial", d, "clustered binomial, Ntrials = cbind(k, m)",
                  Ntrials = cbind(d$k, d$m))
}

## nbinomial2: y failures before Ntrials successes.
models$nbinomial2 <- function() {
    d <- covariates(1704)
    n <- nrow(d)
    d$Ntrials <- sample(2:8, n, replace = TRUE)
    d$y <- rnbinom(n, size = d$Ntrials, prob = plogis(0.3 + 0.5 * d$x + group_effect[d$g]))
    family_golden("nbinomial2", y ~ 1 + x + f(g, model = "iid"), "nbinomial2", d,
                  "nbinomial2 with an iid group effect", Ntrials = Ntrials)
}

## betabinomialna: the normal approximation of the beta-binomial.
models$betabinomialna <- function() {
    d <- covariates(1705)
    n <- nrow(d)
    d$Ntrials <- sample(10:30, n, replace = TRUE)
    d$s <- round(runif(n, 0.5, 1.5), 4)
    mu <- plogis(0.2 + 0.5 * d$x)
    rho <- 0.1
    p <- rbeta(n, mu * (1 - rho) / rho, (1 - mu) * (1 - rho) / rho)
    d$y <- rbinom(n, d$Ntrials, p)
    family_golden("betabinomialna", y ~ 1 + x, "betabinomialna", d, "betabinomialna with scale",
                  Ntrials = Ntrials, scale = s)
}

## Zero-inflated beta-binomial, types 0, 1 and 2.
zibb_data <- function(seed, type) {
    d <- covariates(seed, n = 80)
    n <- nrow(d)
    d$Ntrials <- sample(5:15, n, replace = TRUE)
    p <- plogis(0.3 + 0.6 * d$x)
    rho <- 0.15
    b <- rbinom(n, d$Ntrials, rbeta(n, p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho))
    pz <- if (type == 2) 1 - p^1.5 else rep(0.25, n)
    zero <- runif(n) < pz
    if (type == 0) {
        while (any(b[!zero] == 0)) {
            k <- which(!zero & b == 0)
            b[k] <- rbinom(length(k), d$Ntrials[k], rbeta(length(k), p[k] * (1 - rho) / rho, (1 - p[k]) * (1 - rho) / rho))
        }
    }
    d$y <- ifelse(zero, 0, b)
    d
}
models$zeroinflatedbetabinomial0 <- function() {
    d <- zibb_data(1706, 0)
    family_golden("zeroinflatedbetabinomial0", y ~ 1 + x, "zeroinflatedbetabinomial0", d,
                  "zero-inflated beta-binomial, type 0", Ntrials = Ntrials)
}
models$zeroinflatedbetabinomial1 <- function() {
    d <- zibb_data(1707, 1)
    family_golden("zeroinflatedbetabinomial1", y ~ 1 + x, "zeroinflatedbetabinomial1", d,
                  "zero-inflated beta-binomial, type 1", Ntrials = Ntrials)
}
models$zeroinflatedbetabinomial2 <- function() {
    d <- zibb_data(1708, 2)
    family_golden("zeroinflatedbetabinomial2", y ~ 1 + x, "zeroinflatedbetabinomial2", d,
                  "zero-inflated beta-binomial, type 2", Ntrials = Ntrials)
}

## Zero- and N-inflated binomial, type 3.
models$zeroninflatedbinomial3 <- function() {
    d <- covariates(1709, n = 80)
    n <- nrow(d)
    d$Ntrials <- sample(4:10, n, replace = TRUE)
    p <- plogis(0.2 + 0.8 * d$x)
    p0 <- p^1.5 / (1 + p^1.5 + (1 - p)^2)
    pN <- (1 - p)^2 / (1 + p^1.5 + (1 - p)^2)
    u <- runif(n)
    d$y <- ifelse(u < p0, 0, ifelse(u < p0 + pN, d$Ntrials, rbinom(n, d$Ntrials, p)))
    family_golden("zeroninflatedbinomial3", y ~ 1 + x, "zeroninflatedbinomial3", d,
                  "zero- and N-inflated binomial, type 3", Ntrials = Ntrials)
}

## ---------------------------------------------------------------------------
## Poisson variants

## Zero-inflated censored Poisson, types 0 and 1, counts in [2, 4] censored.
zicp_data <- function(seed, type) {
    d <- covariates(seed, n = 80)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    mu <- d$E * exp(0.8 + 0.5 * d$x)
    y <- rpois(n, mu)
    if (type == 0) {
        while (any(y == 0)) y[y == 0] <- rpois(sum(y == 0), mu[y == 0])
    }
    d$y <- ifelse(runif(n) < 0.2, 0, y)
    d
}
models$zeroinflatedcenpoisson0 <- function() {
    d <- zicp_data(1710, 0)
    family_golden("zeroinflatedcenpoisson0", y ~ 1 + x, "zeroinflatedcenpoisson0", d,
                  "zero-inflated censored Poisson, type 0, [2, 4] censored", E = E,
                  control.family = list(cenpoisson.I = c(2, 4)))
}
models$zeroinflatedcenpoisson1 <- function() {
    d <- zicp_data(1711, 1)
    family_golden("zeroinflatedcenpoisson1", y ~ 1 + x, "zeroinflatedcenpoisson1", d,
                  "zero-inflated censored Poisson, type 1, [2, 4] censored", E = E,
                  control.family = list(cenpoisson.I = c(2, 4)))
}

## Generalised Poisson (p fixed at 1, the default) and with p free.
gpoisson_data <- function(seed) {
    d <- covariates(seed)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$y <- rnbinom(n, size = 3, mu = d$E * exp(1 + 0.5 * d$x + group_effect[d$g]))
    d
}
models$gpoisson <- function() {
    d <- gpoisson_data(1712)
    family_golden("gpoisson", y ~ 1 + x + f(g, model = "iid"), "gpoisson", d,
                  "generalised Poisson (p = 1) with an iid group effect", E = E)
}
models$gpoisson_p <- function() {
    d <- gpoisson_data(1713)
    family_golden("gpoisson_p", y ~ 1 + x, "gpoisson", d, "generalised Poisson with p free", E = E,
                  control.family = list(hyper = list(p = list(fixed = FALSE))))
}

## Normal approximation of the Poisson, and the zero-truncated Poisson.
models$npoisson <- function() {
    d <- covariates(1714)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$y <- rpois(n, d$E * exp(2 + 0.4 * d$x))
    family_golden("npoisson", y ~ 1 + x, "npoisson", d, "normal approximation of the Poisson", E = E)
}
models$nzpoisson <- function() {
    d <- covariates(1715)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    mu <- d$E * exp(0.3 + 0.6 * d$x + group_effect[d$g])
    y <- rpois(n, mu)
    while (any(y == 0)) y[y == 0] <- rpois(sum(y == 0), mu[y == 0])
    d$y <- y
    family_golden("nzpoisson", y ~ 1 + x + f(g, model = "iid"), "nzpoisson", d,
                  "zero-truncated Poisson with an iid group effect", E = E)
}

## Bell distribution: mean E exp(eta) = lambda exp(lambda).
models$bell <- function() {
    d <- covariates(1716)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$y <- rpois(n, d$E * exp(0.5 + 0.5 * d$x)) + rbinom(n, 2, 0.3)
    family_golden("bell", y ~ 1 + x, "bell", d, "Bell", E = E)
}

## Poisson special1: one-inflated zero-truncated Poisson.
models$poisson_special1 <- function() {
    d <- covariates(1717)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    mu <- d$E * exp(1 + 0.5 * d$x)
    y <- rpois(n, mu)
    while (any(y == 0)) y[y == 0] <- rpois(sum(y == 0), mu[y == 0])
    d$y <- ifelse(runif(n) < 0.25, 1, y)
    family_golden("poisson_special1", y ~ 1 + x, "poisson.special1", d,
                  "one-inflated zero-truncated Poisson", E = E)
}

## Gamma-count: renewal counts with gamma waiting times.
rgammacount <- function(alpha, beta, T) {
    sapply(seq_along(beta), function(i) {
        t <- 0
        k <- 0L
        repeat {
            t <- t + rgamma(1, shape = alpha, rate = beta[i])
            if (t > T[i]) break
            k <- k + 1L
        }
        k
    })
}
models$gammacount <- function() {
    d <- covariates(1718)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    alpha <- 1.8
    d$y <- rgammacount(alpha, alpha * d$E * exp(1 + 0.4 * d$x), rep(1, n))
    family_golden("gammacount", y ~ 1 + x, "gammacount", d, "gamma-count, alpha = 1.8", E = E)
}
models$gammacountmean <- function() {
    d <- covariates(1719)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$T <- round(runif(n, 0.5, 3), 4)
    alpha <- 0.7
    d$y <- rgammacount(alpha, alpha * d$E * exp(0.8 + 0.4 * d$x) + 1 / (2 * d$T), d$T)
    Y <- inla.mdata(cbind(d$y, d$T, d$E))
    family_golden("gammacountmean", Y ~ 1 + x, "gammacountmean", d, "gamma-count (mean), alpha = 0.7",
                  data = list(Y = Y, x = d$x))
}

## ---------------------------------------------------------------------------
## Stratified models

models$zeroinflatednbinomial1strata2 <- function() {
    d <- covariates(1720, n = 80)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$strata <- rep(1:2, length.out = n)
    y <- rnbinom(n, size = 5, mu = d$E * exp(1 + 0.5 * d$x))
    d$y <- ifelse(runif(n) < c(0.1, 0.4)[d$strata], 0, y)
    family_golden("zeroinflatednbinomial1strata2", y ~ 1 + x, "zeroinflatednbinomial1strata2", d,
                  "zero-inflated nbinomial type 1, zero-probability by stratum", E = E, strata = strata)
}
models$zeroinflatednbinomial1strata3 <- function() {
    d <- covariates(1721, n = 80)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$strata <- rep(1:2, length.out = n)
    y <- rnbinom(n, size = c(2, 10)[d$strata], mu = d$E * exp(1 + 0.5 * d$x))
    d$y <- ifelse(runif(n) < 0.2, 0, y)
    family_golden("zeroinflatednbinomial1strata3", y ~ 1 + x, "zeroinflatednbinomial1strata3", d,
                  "zero-inflated nbinomial type 1, size by stratum", E = E, strata = strata)
}
models$tstrata <- function() {
    d <- covariates(1722, n = 90)
    n <- nrow(d)
    d$s <- round(runif(n, 0.5, 2), 4)
    d$strata <- rep(1:3, length.out = n)
    sdev <- c(0.5, 1, 2)[d$strata]
    d$y <- signif(1 + 0.5 * d$x + sdev * rt(n, df = 6) / sqrt(6 / 4) / sqrt(d$s), 6)
    family_golden("tstrata", y ~ 1 + x, "tstrata", d, "Student-t with a precision for each of 3 strata",
                  scale = s, strata = strata)
}

## ---------------------------------------------------------------------------
## Continuous families

## Responses in (0, 1) to 6 significant digits, away from the ends.
unit_interval <- function(y) signif(pmin(pmax(y, 1e-5), 1 - 1e-5), 6)

models$logistic <- function() {
    d <- covariates(1730)
    n <- nrow(d)
    d$s <- round(runif(n, 0.5, 2), 4)
    kappa <- 2 * d$s * pi / sqrt(3)
    d$y <- signif(1 + 0.5 * d$x + group_effect[d$g] + rlogis(n, scale = 1 / kappa), 6)
    family_golden("logistic", y ~ 1 + x + f(g, model = "iid"), "logistic", d,
                  "logistic with scale and an iid group effect", scale = s)
}
models$simplex <- function() {
    d <- covariates(1731)
    n <- nrow(d)
    d$s <- round(runif(n, 0.5, 2), 4)
    d$y <- unit_interval(plogis(0.3 + 0.6 * d$x + rnorm(n, 0, 0.4)))
    family_golden("simplex", y ~ 1 + x, "simplex", d, "simplex with scale", scale = s)
}
models$exppower <- function() {
    d <- covariates(1732)
    n <- nrow(d)
    d$s <- round(runif(n, 0.5, 2), 4)
    d$y <- signif(1 + 0.5 * d$x + 0.5 * rt(n, df = 5) / sqrt(d$s), 6)
    family_golden("exppower", y ~ 1 + x, "exppower", d, "exponential power with scale", scale = s)
}
models$qkumar <- function() {
    d <- covariates(1733)
    n <- nrow(d)
    q <- 0.5
    kappa <- plogis(0.2 + 0.5 * d$x)
    phi <- 1.5
    beta <- log(1 - q) / log(1 - exp(-phi))
    alpha <- log(1 - (1 - q)^(1 / beta)) / log(kappa)
    d$y <- unit_interval((1 - (1 - runif(n))^(1 / beta))^(1 / alpha))
    family_golden("qkumar", y ~ 1 + x, "qkumar", d, "Kumaraswamy, eta the logit of the median",
                  control.family = list(control.link = list(quantile = q)))
}
rqloglogistic <- function(n, yq, alpha, q) {
    u <- runif(n)
    yq * ((1 / q - 1) * u / (1 - u))^(1 / alpha)
}
models$qloglogistic <- function() {
    d <- covariates(1734)
    n <- nrow(d)
    d$y <- signif(rqloglogistic(n, exp(0.3 + 0.4 * d$x), 3, 0.5), 6)
    family_golden("qloglogistic", y ~ 1 + x, "qloglogistic", d, "log-logistic, eta the log of the median",
                  control.family = list(control.link = list(quantile = 0.5)))
}
models$qloglogisticsurv <- function() {
    d <- covariates(1735)
    n <- nrow(d)
    t <- rqloglogistic(n, exp(0.3 + 0.4 * d$x), 2.5, 0.75)
    cens <- runif(n, 1, 4)
    d$event <- as.integer(t <= cens)
    d$time <- signif(pmin(t, cens), 6)
    d$truncation <- rep(0, n)
    resp <- inla.surv(d$time, d$event)
    family_golden("qloglogisticsurv", resp ~ 1 + x, "qloglogisticsurv", d,
                  "qloglogisticsurv variant 1, right censoring, eta the log of the 0.75 quantile",
                  data = list(resp = resp, x = d$x),
                  control.family = list(variant = 1, control.link = list(quantile = 0.75)))
}
models$mgamma <- function() {
    d <- covariates(1736)
    n <- nrow(d)
    d$s <- round(runif(n, 0.5, 2), 4)
    phi <- 5 * d$s
    delta <- 0.5 * (sqrt(phi * (phi + 4)) + phi)
    d$y <- signif(rgamma(n, shape = 1 + delta, rate = delta / exp(0.4 + 0.5 * d$x)), 6)
    family_golden("mgamma", y ~ 1 + x, "mgamma", d, "modal gamma with scale", scale = s)
}
models$mgammasurv <- function() {
    d <- covariates(1737)
    n <- nrow(d)
    delta <- 0.5 * (sqrt(3 * (3 + 4)) + 3)
    t <- rgamma(n, shape = 1 + delta, rate = delta / exp(0.4 + 0.5 * d$x))
    cens <- runif(n, 1, 4)
    d$event <- as.integer(t <= cens)
    d$time <- signif(pmin(t, cens), 6)
    d$truncation <- rep(0, n)
    resp <- inla.surv(d$time, d$event)
    family_golden("mgammasurv", resp ~ 1 + x, "mgammasurv", d, "modal gamma survival, right censoring",
                  data = list(resp = resp, x = d$x))
}
models$gammasv <- function() {
    d <- covariates(1738)
    n <- nrow(d)
    d$s <- round(runif(n, 0.5, 2), 4)
    mu <- exp(0.6 + 0.4 * d$x)
    d$y <- signif(rgamma(n, shape = 4 * d$s * mu, rate = 4 * d$s), 6)
    family_golden("gammasv", y ~ 1 + x, "gammasv", d, "gamma with constant rate, with scale", scale = s)
}
models$gammajw <- function() {
    d <- covariates(1739)
    n <- nrow(d)
    d$y <- signif(rgamma(n, shape = exp(0.8 + 0.4 * d$x), rate = 1), 6)
    family_golden("gammajw", y ~ 1 + x + f(g, model = "iid"), "gammajw", d, "gammajw with an iid group effect")
}
models$gammajwsurv <- function() {
    d <- covariates(1740)
    n <- nrow(d)
    t <- rgamma(n, shape = exp(0.8 + 0.4 * d$x), rate = 1)
    cens <- runif(n, 1, 5)
    d$event <- as.integer(t <= cens)
    d$time <- signif(pmin(t, cens), 6)
    d$truncation <- rep(0, n)
    resp <- inla.surv(d$time, d$event)
    family_golden("gammajwsurv", resp ~ 1 + x, "gammajwsurv", d, "gammajw survival, right censoring",
                  data = list(resp = resp, x = d$x))
}
models$obeta <- function() {
    d <- covariates(1741, n = 80)
    n <- nrow(d)
    eta <- 0.3 + 0.8 * d$x
    p0 <- 1 - plogis(eta + 1.5)
    p1 <- plogis(eta - 1.5)
    u <- runif(n)
    mu <- plogis(eta)
    yb <- unit_interval(rbeta(n, 8 * mu, 8 * (1 - mu)))
    d$y <- ifelse(u < p0, 0, ifelse(u < p0 + p1, 1, yb))
    family_golden("obeta", y ~ 1 + x, "obeta", d, "ordered beta")
}
models$dgompertzsurv <- function() {
    d <- covariates(1742)
    n <- nrow(d)
    mu <- exp(-0.3 + 0.4 * d$x)
    alpha <- -0.3
    ## defective: P(T = Inf) = exp(mu/alpha); T = log1p(alpha * E / mu)/alpha for E < -mu/alpha
    e <- rexp(n)
    t <- ifelse(e < -mu / alpha, log1p(alpha * e / mu) / alpha, Inf)
    cens <- runif(n, 1, 5)
    d$event <- as.integer(t <= cens)
    d$time <- signif(pmin(t, cens), 6)
    d$truncation <- rep(0, n)
    resp <- inla.surv(d$time, d$event)
    family_golden("dgompertzsurv", resp ~ 1 + x, "dgompertzsurv", d, "defective Gompertz survival, right censoring",
                  data = list(resp = resp, x = d$x))
}

## The discrete generalised Pareto, eta the log of the median of the
## continuous one.
models$dgp <- function() {
    d <- covariates(1744)
    n <- nrow(d)
    xi <- 0.3
    q <- exp(1 + 0.3 * d$x)
    sigma <- xi * q / (2^xi - 1)
    d$y <- floor(sigma / xi * (runif(n)^(-xi) - 1))
    family_golden("dgp", y ~ 1 + x, "dgp", d, "discrete generalised Pareto, median link",
                  control.family = list(control.link = list(quantile = 0.5)))
}

## Stochastic volatility with log-normal and skew-normal noise.
stochvol_m17 <- function(name, seed, response, m = 200) {
    set.seed(seed)
    h <- as.numeric(arima.sim(list(ar = 0.9), n = m, sd = 0.5)) - 0.5
    d <- data.frame(t = 1:m, y = signif(response(m, h), 6))
    family_golden(name, y ~ 1 + f(t, model = "ar1"), name, d, paste(name, "with an AR(1) log-variance"))
}
models$stochvolln <- function() stochvol_m17("stochvolln", 1745, function(m, h) 0.2 - 0.5 * exp(h) + exp(h / 2) * rnorm(m))
models$stochvolsn <- function() stochvol_m17("stochvolsn", 1746, function(m, h) {
    delta <- 0.95
    z <- delta * abs(rnorm(m)) + sqrt(1 - delta^2) * rnorm(m)
    exp(h / 2) * (z - delta * sqrt(2 / pi)) / sqrt(1 - 2 * delta^2 / pi)
}, m = 300)

## Gaussian variants: aggregated observations, precision or mean from a
## second (simple) linear predictor, and a two-part probability model.
models$agaussian <- function() {
    d <- covariates(1747)
    n <- nrow(d)
    reps <- sample(1:4, n, replace = TRUE)
    s <- lapply(reps, function(k) round(runif(k, 0.5, 2), 4))
    yy <- lapply(seq_len(n), function(i) signif(1 + 0.5 * d$x[i] + rnorm(reps[i]) / sqrt(2 * s[[i]]), 6))
    A <- inla.agaussian(yy, s)
    d$v <- pmax(0, signif(A$Y1, 6))
    d$ldet <- signif(A$Y2, 6)
    d$m <- A$Y3
    d$nrep <- A$Y4
    d$y <- signif(A$Y5, 6)
    Y <- inla.mdata(cbind(d$v, d$ldet, d$m, d$nrep, d$y))
    family_golden("agaussian", Y ~ 1 + x, "agaussian", d, "aggregated Gaussian, 1 to 4 scaled replicates",
                  data = list(Y = Y, x = d$x))
}
models$ggaussian <- function() {
    d <- covariates(1748)
    n <- nrow(d)
    d$s <- round(runif(n, 0.5, 2), 4)
    d$z <- round(rnorm(n), 4)
    d$y <- signif(1 + 0.5 * d$x + rnorm(n) / sqrt(d$s * exp(1.5 + 0.5 * d$z)), 6)
    Y <- inla.mdata(d$y, d$s, 1, d$z)
    family_golden("ggaussian", Y ~ 1 + x, "ggaussian", d, "Gaussian with log precision 1.5 + 0.5 z (scale s)",
                  data = list(Y = Y, x = d$x))
}
models$ggaussianS <- function() {
    d <- covariates(1749)
    n <- nrow(d)
    d$off <- round(runif(n), 4)
    d$z <- round(rnorm(n), 4)
    d$y <- signif(d$off + 0.5 + 0.8 * d$z + rnorm(n) / sqrt(exp(1 + 0.5 * d$x)), 6)
    Y <- inla.mdata(d$y, d$off, 1, d$z)
    family_golden("ggaussianS", Y ~ 1 + x, "ggaussianS", d, "Gaussian with mean off + b1 + b2 z, eta the log precision",
                  data = list(Y = Y, x = d$x))
}
models$gaussianjw <- function() {
    d <- covariates(1750)
    n <- nrow(d)
    p <- plogis(0.5 + 0.6 * d$x)
    d$df <- sample(10:40, n, replace = TRUE)
    d$size <- d$df
    va <- p * (1 - p) / d$size
    d$v <- signif(rchisq(n, df = d$df) * va / d$df, 6)
    d$y <- signif(rnorm(n, p, sqrt(va)), 6)
    Y <- inla.mdata(d$y, d$v, d$size, d$df)
    family_golden("gaussianjw", Y ~ 1 + x, "gaussianjw", d, "GaussianJW", data = list(Y = Y, x = d$x))
}

## Log-periodogram ordinates: y = eta + log(E), E standard exponential.
models$logperiodogram <- function() {
    d <- covariates(1754)
    n <- nrow(d)
    d$y <- signif(0.5 + 0.4 * d$x + log(rexp(n)), 6)
    family_golden("logperiodogram", y ~ 1 + x + f(g, model = "iid"), "logperiodogram", d,
                  "log-periodogram with an iid group effect")
}

## Censored negative binomial with per-observation intervals, and thinned and
## randomly censored Poisson counts.
models$cennbinomial2 <- function() {
    d <- covariates(1751)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$y <- rnbinom(n, size = 3, mu = d$E * exp(1 + 0.4 * d$x))
    kind <- rep(1:4, length.out = n)
    d$low <- ifelse(kind == 1, -1, ifelse(kind == 2, pmax(d$y - 1, 0), ifelse(kind == 3, d$y, 0)))
    d$high <- ifelse(kind == 1, -1, ifelse(kind == 2, d$y + 1, ifelse(kind == 3, -1, d$y + 2)))
    Y <- inla.mdata(cbind(d$y, d$low, d$high))
    family_golden("cennbinomial2", Y ~ 1 + x, "cennbinomial2", d, "cennbinomial2 with per-observation intervals",
                  data = list(Y = Y, x = d$x), E = d$E)
}
tpoisson_data <- function(seed) {
    d <- covariates(seed, n = 80)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$off <- round(rnorm(n, sd = 0.3), 4)
    d$z <- round(rnorm(n), 4)
    d$event <- sample(c(1, 0), n, prob = c(0.6, 0.4), replace = TRUE)
    d
}
models$tpoisson <- function() {
    d <- tpoisson_data(1752)
    n <- nrow(d)
    prob <- ifelse(d$event == 1, 1, plogis(d$off + 0.5 + 0.6 * d$z))
    d$y <- rpois(n, prob * d$E * exp(1 + 0.3 * d$x))
    Y <- inla.mdata(d$y, d$E, d$event, d$off, 1, d$z)
    family_golden("tpoisson", Y ~ 1 + x, "tpoisson", d, "thinned Poisson", data = list(Y = Y, x = d$x),
                  control.family = list(hyper = list(beta1 = list(param = c(0, 1)), beta2 = list(param = c(0, 1)))))
}
models$rcpoisson <- function() {
    d <- tpoisson_data(1753)
    n <- nrow(d)
    d$event <- sample(c(1, 0, 2), n, prob = c(0.5, 0.2, 0.3), replace = TRUE)
    mu <- d$E * exp(1 + 0.3 * d$x)
    y <- rpois(n, mu)
    yy <- rpois(n, mu)
    prob <- plogis(d$off + 0.5 + 0.6 * d$z)
    censor <- d$event == 0 | (d$event == 2 & runif(n) > prob)
    d$y <- ifelse(censor, pmin(y, yy), y)
    Y <- inla.mdata(d$y, d$E, d$event, d$off, 1, d$z)
    family_golden("rcpoisson", Y ~ 1 + x, "rcpoisson", d, "randomly censored Poisson", data = list(Y = Y, x = d$x),
                  control.family = list(hyper = list(beta1 = list(param = c(0, 1)), beta2 = list(param = c(0, 1)))))
}

## ---------------------------------------------------------------------------
## Links and a variant without other goldens (the family-area audit): the
## binomial with R-INLA's cloglog, ccloglog, loglog and cauchit links, the
## negative binomial's variant 1, the exponential survival model with the
## neglog link and the gamma with the inverse link.

binomial_link_golden <- function(link, inverse, seed) {
    d <- covariates(seed)
    n <- nrow(d)
    d$Ntrials <- sample(3:12, n, replace = TRUE)
    d$y <- rbinom(n, d$Ntrials, inverse(-0.3 + 0.6 * d$x + group_effect[d$g]))
    family_golden(paste0("binomial_", link), y ~ 1 + x + f(g, model = "iid"), "binomial", d,
                  paste("binomial with the", link, "link and an iid group effect"), Ntrials = Ntrials,
                  control.family = list(control.link = list(model = link)))
}
models$binomial_cloglog <- function() binomial_link_golden("cloglog", function(e) 1 - exp(-exp(e)), 1781)
models$binomial_ccloglog <- function() binomial_link_golden("ccloglog", function(e) exp(-exp(-e)), 1782)
models$binomial_loglog <- function() binomial_link_golden("loglog", function(e) exp(-exp(-e)), 1783)
models$binomial_cauchit <- function() binomial_link_golden("cauchit", function(e) 0.5 + atan(e) / pi, 1784)

## nbinomial variant 1: the size scales with E (size n E, mean E exp(eta)).
models$nbinomial_variant1 <- function() {
    d <- covariates(1785)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$y <- rnbinom(n, size = 4 * d$E, mu = d$E * exp(1 + 0.5 * d$x))
    family_golden("nbinomial_variant1", y ~ 1 + x, "nbinomial", d, "nbinomial variant 1 (size n E)", E = E,
                  control.family = list(variant = 1))
}

## exponentialsurv with the neglog link: the rate exp(-eta), right censoring.
models$exponentialsurv_neglog <- function() {
    d <- covariates(1786)
    n <- nrow(d)
    t <- rexp(n, rate = exp(-(0.5 + 0.4 * d$x)))
    cens <- runif(n, 1, 6)
    d$event <- as.integer(t <= cens)
    d$time <- signif(pmin(t, cens), 6)
    d$truncation <- rep(0, n)
    resp <- inla.surv(d$time, d$event)
    family_golden("exponentialsurv_neglog", resp ~ 1 + x, "exponentialsurv", d,
                  "exponential survival with the neglog link, right censoring", data = list(resp = resp, x = d$x),
                  control.family = list(control.link = list(model = "neglog")))
}

## gamma with the inverse link, the mean 1/eta. R-INLA's program has the link
## (link_inverse), but its R interface lists it for no family, so the model
## adds it to the gamma's links in R-INLA's cached model table. The offset
## keeps eta away from 0 at R-INLA's starting point (x = 0).
models$gamma_inverse <- function() {
    env <- INLA:::inla.get.inlaEnv()
    m <- inla.models()
    m$likelihood$gamma$link <- unique(c(m$likelihood$gamma$link, "inverse"))
    assign("inla.models", m, envir = env)
    d <- covariates(1787)
    n <- nrow(d)
    d$off <- rep(1.5, n)
    d$y <- signif(rgamma(n, shape = 4, rate = 4 * (1.7 + 0.3 * d$x)), 6)
    family_golden("gamma_inverse", y ~ 1 + x, "gamma", d, "gamma with the inverse link (mean 1/eta), offset 1.5",
                  offset = off, control.family = list(control.link = list(model = "inverse")))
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
