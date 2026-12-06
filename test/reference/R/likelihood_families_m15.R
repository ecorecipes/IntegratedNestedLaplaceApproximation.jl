## Likelihood families and links of M15: links with hyperparameters or
## covariates (logoffset, logitoffset, robit), quantile links, and the
## families stdgaussian, gompertz(surv), cenpoisson(2), zero-inflated type 2,
## stochvol(t, nig), gp, sn, tweedie (also with trace amounts), cure models,
## censored beta, pom (also with a group effect), coxph
## and bgev. One golden file per model, named family_<name>. Inputs are
## exact in R-INLA's 7-digit files (covariates to 4 decimals, continuous
## responses to 6 significant digits).
##
## Run all models, or only those named on the command line:
##   Rscript test/reference/R/likelihood_families_m15.R gp sn
source(file.path("test", "reference", "R", "golden_io.R"))

n <- 40
covariates <- function(seed, n = 40) {
    set.seed(seed)
    data.frame(x = round(rnorm(n), 4), g = rep(1:5, length.out = n))
}
group_effect <- c(-0.3, 0.2, 0.1, -0.1, 0.25)

family_golden <- function(name, formula, family, d, description, ...) {
    r <- golden_inla(formula, family = family, data = d, ...)
    write_golden(paste0("family_", name),
                 inputs = list(data = as.list(d), formula = deparse(formula), family = family),
                 output = golden_extract(r), description = description)
}

models <- list()

## stdgaussian: unit precision times `scale`.
models$stdgaussian <- function() {
    d <- covariates(401)
    d$s <- round(runif(n, 0.5, 2), 4)
    d$y <- signif(1 + 0.5 * d$x + group_effect[d$g] + rnorm(n) / sqrt(d$s), 6)
    family_golden("stdgaussian", y ~ 1 + x + f(g, model = "iid"), "stdgaussian", d,
                  "stdgaussian with scale and an iid group effect", scale = s)
}

## Poisson with the logoffset link: mean E * (beta * z + exp(eta)), beta
## fixed at 1 (the default) and free.
models$poisson_logoffset <- function() {
    d <- covariates(402)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$z <- round(runif(n, 0, 2), 4)
    d$y <- rpois(n, d$E * (d$z + exp(0.2 + 0.5 * d$x)))
    family_golden("poisson_logoffset", y ~ 1 + x, "poisson", d,
                  "poisson with the logoffset link (beta fixed at 1)", E = E, link.covariates = z,
                  control.family = list(control.link = list(model = "logoffset", variant = 0)))
}
models$poisson_logoffset_beta <- function() {
    d <- covariates(403)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$z <- round(runif(n, 0, 2), 4)
    d$y <- rpois(n, d$E * (1.5 * d$z + exp(0.3 + 0.5 * d$x)))
    family_golden("poisson_logoffset_beta", y ~ 1 + x, "poisson", d,
                  "poisson with the logoffset link and a free beta", E = E, link.covariates = z,
                  control.family = list(control.link = list(model = "logoffset", variant = 0,
                                                            hyper = list(beta = list(fixed = FALSE)))))
}

## Binomial with the logitoffset link (probability floor pi, free) and the
## robit link (dof fixed at 7, the default).
models$binomial_logitoffset <- function() {
    d <- covariates(404)
    d$Ntrials <- sample(5:15, n, replace = TRUE)
    d$y <- rbinom(n, d$Ntrials, 0.2 + 0.8 * plogis(-0.5 + 0.8 * d$x))
    family_golden("binomial_logitoffset", y ~ 1 + x, "binomial", d,
                  "binomial with the logitoffset link", Ntrials = Ntrials,
                  control.family = list(control.link = list(model = "logitoffset")))
}
models$binomial_robit <- function() {
    d <- covariates(405)
    d$Ntrials <- sample(5:15, n, replace = TRUE)
    d$y <- rbinom(n, d$Ntrials, pt((0.3 + 0.8 * d$x) / sqrt(7 / 5), df = 7))
    family_golden("binomial_robit", y ~ 1 + x + f(g, model = "iid"), "binomial", d,
                  "binomial with the robit link (dof fixed at 7) and an iid group effect", Ntrials = Ntrials,
                  control.family = list(control.link = list(model = "robit")))
}

## Quantile links: Poisson, binomial (individual and population), Weibull
## and gamma. R-INLA's binomial family crashes with a quantile link (it frees
## Ntrials before the link reads them, inla-parse.c), so the binomial goldens
## use xbinomial, which is the same likelihood for integer responses.
models$poisson_quantile <- function() {
    d <- covariates(406)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$y <- rpois(n, d$E * exp(0.8 + 0.4 * d$x))
    family_golden("poisson_quantile", y ~ 1 + x + f(g, model = "iid"), "poisson", d,
                  "poisson with the quantile link (alpha = 0.75) and an iid group effect", E = E,
                  control.family = list(control.link = list(model = "quantile", quantile = 0.75)))
}
models$binomial_quantile <- function() {
    d <- covariates(407)
    d$Ntrials <- sample(5:15, n, replace = TRUE)
    ## the link maps eta onto success probabilities in (1 - alpha, 1)
    d$y <- rbinom(n, d$Ntrials, plogis(0.3 + 0.6 * d$x))
    family_golden("binomial_quantile", y ~ 1 + x, "xbinomial", d,
                  "binomial with the quantile link (alpha = 0.9)", Ntrials = Ntrials,
                  control.family = list(control.link = list(model = "quantile", quantile = 0.9)))
}
models$binomial_pquantile <- function() {
    d <- covariates(408)
    d$Ntrials <- sample(5:15, n, replace = TRUE)
    d$y <- rbinom(n, d$Ntrials, plogis(-0.2 + 0.6 * d$x))
    family_golden("binomial_pquantile", y ~ 1 + x, "xbinomial", d,
                  "binomial with the population quantile link (alpha = 0.5)", Ntrials = Ntrials,
                  control.family = list(control.link = list(model = "pquantile", quantile = 0.5)))
}
models$weibull_quantile <- function() {
    d <- covariates(409)
    lambda <- exp(-0.2 + 0.4 * d$x)
    d$y <- signif((rexp(n) / lambda)^(1 / 1.5), 6)
    family_golden("weibull_quantile", y ~ 1 + x, "weibull", d,
                  "weibull variant 0 with the quantile link (alpha = 0.5)",
                  control.family = list(control.link = list(model = "quantile", quantile = 0.5)))
}
models$gamma_quantile <- function() {
    d <- covariates(410)
    d$s <- round(runif(n, 0.5, 2), 4)
    mu <- exp(0.3 + 0.5 * d$x)
    d$y <- signif(rgamma(n, shape = 6 * d$s, rate = 6 * d$s / mu), 6)
    family_golden("gamma_quantile", y ~ 1 + x, "gamma", d,
                  "gamma with scale and the quantile link (alpha = 0.5)", scale = s,
                  control.family = list(control.link = list(model = "quantile", quantile = 0.5)))
}

## Gompertz (hazard mu * exp(alpha * y)) and its survival version.
models$gompertz <- function() {
    d <- covariates(411)
    mu <- exp(-0.5 + 0.4 * d$x)
    alpha <- 0.8
    d$y <- signif(log1p(alpha * rexp(n) / mu) / alpha, 6)
    family_golden("gompertz", y ~ 1 + x, "gompertz", d, "gompertz, alpha = 0.8")
}
models$gompertzsurv <- function() {
    d <- covariates(412)
    mu <- exp(-0.5 + 0.4 * d$x)
    t <- log1p(0.5 * rexp(n) / mu) / 0.5
    cens <- runif(n, 0.5, 3)
    d$event <- as.integer(t <= cens)
    d$time <- signif(pmin(t, cens), 6)
    d$truncation <- rep(0, n)
    resp <- inla.surv(d$time, d$event)
    r <- golden_inla(resp ~ 1 + x, family = "gompertzsurv", data = list(resp = resp, x = d$x))
    write_golden("family_gompertzsurv",
                 inputs = list(data = as.list(d), formula = "inla.surv(time, event) ~ 1 + x", family = "gompertzsurv"),
                 output = golden_extract(r), description = "gompertzsurv, right censoring, alpha = 0.5")
}

## Censored Poisson: one interval for all data (cenpoisson) and one per
## observation (cenpoisson2, low < 0: uncensored, high < 0: infinite).
models$cenpoisson <- function() {
    d <- covariates(413)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$y <- rpois(n, d$E * exp(1 + 0.4 * d$x + group_effect[d$g]))
    family_golden("cenpoisson", y ~ 1 + x + f(g, model = "iid"), "cenpoisson", d,
                  "cenpoisson, counts in [2, 4] censored", E = E,
                  control.family = list(cenpoisson.I = c(2, 4)))
}
models$cenpoisson2 <- function() {
    d <- covariates(414)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$y <- rpois(n, d$E * exp(1 + 0.4 * d$x))
    kind <- rep(1:4, length.out = n)
    d$low <- ifelse(kind == 1, -1, ifelse(kind == 2, pmax(d$y - 1, 0), ifelse(kind == 3, d$y, 0)))
    d$high <- ifelse(kind == 1, -1, ifelse(kind == 2, d$y + 1, ifelse(kind == 3, -1, d$y + 2)))
    Y <- inla.mdata(cbind(d$y, d$low, d$high))
    r <- golden_inla(Y ~ 1 + x, family = "cenpoisson2", data = list(Y = Y, x = d$x), E = d$E)
    write_golden("family_cenpoisson2",
                 inputs = list(data = as.list(d), formula = "inla.mdata(y, low, high) ~ 1 + x", family = "cenpoisson2"),
                 output = golden_extract(r), description = "cenpoisson2 with per-observation intervals")
}

## Zero-inflated type 2: zero probability 1 - (mu/(1 + mu))^alpha (Poisson,
## negative binomial) or 1 - p^alpha (binomial).
zeroinflated2 <- function(base, seed) {
    d <- covariates(seed, n = 60)
    m <- nrow(d)
    d$E <- round(runif(m, 0.5, 2), 4)
    d$Ntrials <- sample(4:12, m, replace = TRUE)
    eta <- 0.3 + 0.5 * d$x
    d$y <- sapply(seq_len(m), function(i) {
        if (base == "binomial") {
            p <- plogis(eta[i] - 0.3)
            if (runif(1) < 1 - p^0.5) 0 else rbinom(1, d$Ntrials[i], p)
        } else {
            mu <- d$E[i] * exp(eta[i])
            if (runif(1) < 1 - (mu / (1 + mu))^2) 0
            else if (base == "poisson") rpois(1, mu) else rnbinom(1, size = 4, mu = mu)
        }
    })
    family <- paste0("zeroinflated", base, "2")
    args <- if (base == "binomial") list(Ntrials = d$Ntrials) else list(E = d$E)
    r <- do.call(golden_inla, c(list(y ~ 1 + x, family = family, data = d), args))
    write_golden(paste0("family_", family),
                 inputs = list(data = as.list(d), formula = "y ~ 1 + x", family = family),
                 output = golden_extract(r), description = paste("zero-inflated", base, "type 2"))
}
models$zeroinflatedpoisson2 <- function() zeroinflated2("poisson", 415)
models$zeroinflatedbinomial2 <- function() zeroinflated2("binomial", 416)
models$zeroinflatednbinomial2 <- function() zeroinflated2("nbinomial", 417)

## Stochastic volatility: y ~ N(0, exp(eta)), standardised t and NIG noise,
## with an AR(1) log-variance.
stochvol <- function(name, family, seed, noise) {
    set.seed(seed)
    m <- 80
    h <- as.numeric(arima.sim(list(ar = 0.8), n = m, sd = 0.4)) - 0.5
    d <- data.frame(t = 1:m, y = signif(exp(h / 2) * noise(m), 6))
    family_golden(name, y ~ 1 + f(t, model = "ar1"), family, d, paste(family, "with an AR(1) log-variance"))
}
models$stochvol <- function() stochvol("stochvol", "stochvol", 418, rnorm)
models$stochvolt <- function() stochvol("stochvolt", "stochvolt", 419, function(m) rt(m, df = 5) / sqrt(5 / 3))
models$stochvolnig <- function() stochvol("stochvolnig", "stochvolnig", 420, function(m) rnorm(m) * sqrt(rexp(m)))

## Generalised Pareto, eta the log of the median.
models$gp <- function() {
    d <- covariates(421, n = 60)
    m <- nrow(d)
    xi <- 0.2
    q <- exp(0.5 + 0.3 * d$x)
    sigma <- q * xi / (2^xi - 1)
    d$y <- signif(sigma / xi * (runif(m)^(-xi) - 1), 6)
    family_golden("gp", y ~ 1 + x, "gp", d, "generalised Pareto, median link, xi = 0.2",
                  control.family = list(control.link = list(quantile = 0.5)))
}

## Skew-normal.
models$sn <- function() {
    d <- covariates(422, n = 60)
    m <- nrow(d)
    delta <- 0.9
    z <- delta * abs(rnorm(m)) + sqrt(1 - delta^2) * rnorm(m)
    z <- (z - delta * sqrt(2 / pi)) / sqrt(1 - 2 * delta^2 / pi)
    d$y <- signif(1 + 0.5 * d$x + group_effect[d$g] + 0.5 * z, 6)
    family_golden("sn", y ~ 1 + x + f(g, model = "iid"), "sn", d, "skew-normal with an iid group effect")
}

## Tweedie, p = 1.5.
models$tweedie <- function() {
    d <- covariates(423, n = 60)
    m <- nrow(d)
    mu <- exp(0.2 + 0.5 * d$x)
    p <- 1.5
    phi <- 0.8
    lambda <- mu^(2 - p) / (phi * (2 - p))
    shape <- (2 - p) / (p - 1)
    scale <- phi * (p - 1) * mu^(p - 1)
    N <- rpois(m, lambda)
    d$y <- signif(sapply(seq_len(m), function(i) if (N[i] == 0) 0 else sum(rgamma(N[i], shape, scale = scale[i]))), 6)
    family_golden("tweedie", y ~ 1 + x, "tweedie", d, "tweedie, p = 1.5")
}

## Tweedie with p near 1.5, a large dispersion and small observations (trace
## amounts, as in rainfall to four significant digits): the series' largest
## terms are its first, below max(10, j*), where its lower bound's search
## starts (fix/003-tweedie-series-drops-largest-terms).
models$tweedie_small <- function() {
    d <- covariates(431, n = 60)
    m <- nrow(d)
    mu <- exp(-0.6 + 0.4 * d$x)
    p <- 1.54
    phi <- 1.9
    lambda <- mu^(2 - p) / (phi * (2 - p))
    shape <- (2 - p) / (p - 1)
    scale <- phi * (p - 1) * mu^(p - 1)
    N <- rpois(m, lambda)
    d$y <- signif(sapply(seq_len(m), function(i) if (N[i] == 0) 0 else sum(rgamma(N[i], shape, scale = scale[i]))), 4)
    d$y[c(5, 17, 33)] <- c(0.00023, 0.00041, 0.00012)
    family_golden("tweedie_small", y ~ 1 + x, "tweedie", d, "tweedie, p = 1.54, phi = 1.9, with trace amounts")
}

## Cure models: Weibull and exponential survival with cure covariates
## (intercept and a covariate).
cure_golden <- function(name, family, seed, shape) {
    d <- covariates(seed, n = 60)
    m <- nrow(d)
    d$xc <- round(runif(m, -1, 1), 4)
    cured <- runif(m) < plogis(-0.5 + 0.8 * d$xc)
    t <- (rexp(m) / exp(-0.3 + 0.5 * d$x))^(1 / shape)
    t[cured] <- Inf
    cens <- runif(m, 0.5, 4)
    d$event <- as.integer(t <= cens)
    d$time <- signif(pmin(t, cens), 6)
    d$truncation <- rep(0, m)
    resp <- inla.surv(d$time, d$event, cure = cbind(1, d$xc))
    r <- golden_inla(resp ~ 1 + x, family = family, data = list(resp = resp, x = d$x),
                     control.family = list(hyper = list(beta1 = list(param = c(0, 0.1)),
                                                        beta2 = list(param = c(0, 0.1)))))
    write_golden(paste0("family_", name),
                 inputs = list(data = as.list(d), formula = "inla.surv(time, event, cure = cbind(1, xc)) ~ 1 + x",
                               family = family),
                 output = golden_extract(r), description = paste(family, "with a cure fraction logit(p) = b1 + b2 xc"))
}
models$weibullsurv_cure <- function() cure_golden("weibullsurv_cure", "weibullsurv", 424, 1.5)
models$exponentialsurv_cure <- function() cure_golden("exponentialsurv_cure", "exponentialsurv", 425, 1)

## Beta with censoring of values within 0.05 of 0 or 1.
models$beta_censor <- function() {
    d <- covariates(426, n = 60)
    m <- nrow(d)
    mu <- plogis(0.2 + 0.8 * d$x)
    y <- rbeta(m, 4 * mu, 4 * (1 - mu))
    d$y <- signif(ifelse(y < 0.05, 0, ifelse(y > 0.95, 1, y)), 6)
    family_golden("beta_censor", y ~ 1 + x, "beta", d, "beta with beta.censor.value = 0.05",
                  control.family = list(beta.censor.value = 0.05))
}

## Proportional odds model with 4 classes.
models$pom <- function() {
    d <- covariates(427, n = 80)
    m <- nrow(d)
    eta <- 0.8 * d$x
    alpha <- c(-1, 0, 1.2)
    u <- rlogis(m) + eta
    d$y <- 1 + (u > alpha[1]) + (u > alpha[2]) + (u > alpha[3])
    family_golden("pom", y ~ -1 + x, "pom", d, "proportional odds model, 4 classes")
}

## The same with five classes and a group effect: R-INLA adds pom's Dirichlet
## prior, a joint prior of the cut-points, to log pi(theta | y) where it reads
## the likelihood's hyperparameters, before the latent terms' constants and
## priors (inla.c's extra()).
models$pom_iid <- function() {
    d <- covariates(430, n = 80)
    m <- nrow(d)
    eta <- 0.8 * d$x + 4 * group_effect[d$g]
    alpha <- c(-1.2, -0.3, 0.5, 1.4)
    u <- rlogis(m) + eta
    d$y <- 1 + (u > alpha[1]) + (u > alpha[2]) + (u > alpha[3]) + (u > alpha[4])
    prec <- list(prec = list(prior = "pc.prec", param = c(3, 0.01)))
    family_golden("pom_iid", y ~ -1 + x + f(g, model = "iid", hyper = prec), "pom", d,
                  "proportional odds model, 5 classes, with an iid group effect (pc.prec(3, 0.01))")
}

## Cox proportional hazards through R-INLA's Poisson expansion.
models$coxph <- function() {
    d <- covariates(428)
    t <- rweibull(n, shape = 1.5, scale = exp(-(0.2 + 0.5 * d$x) / 1.5))
    cens <- runif(n, 0.2, 2)
    d$event <- as.integer(t <= cens)
    d$time <- signif(pmin(t, cens), 6)
    d$truncation <- rep(0, n)
    resp <- inla.surv(d$time, d$event)
    r <- golden_inla(resp ~ 1 + x, family = "coxph", data = list(resp = resp, x = d$x))
    cph <- inla.coxph(resp ~ 1 + x, data = list(resp = resp, x = d$x))
    write_golden("family_coxph",
                 inputs = list(data = as.list(d), formula = "inla.surv(time, event) ~ 1 + x", family = "coxph",
                               expanded = as.list(cph$data[, c("y..coxph", "E..coxph", "expand..coxph",
                                                               "baseline.hazard", "baseline.hazard.idx")]),
                               cutpoints = cph$data.list$baseline.hazard.values),
                 output = golden_extract(r), description = "coxph (rw1 baseline hazard, 15 intervals)")
}

## Blended GEV with the default control.bgev.
models$bgev <- function() {
    d <- covariates(429, n = 60)
    m <- nrow(d)
    xi <- 0.1
    sigma <- 0.5
    mu <- 1 + 0.4 * d$x
    d$y <- signif(mu + sigma * ((-log(runif(m)))^(-xi) - 1) / xi, 6)
    Y <- inla.mdata(d$y)
    r <- golden_inla(Y ~ 1 + x, family = "bgev", data = list(Y = Y, x = d$x))
    write_golden("family_bgev",
                 inputs = list(data = as.list(d), formula = "inla.mdata(y) ~ 1 + x", family = "bgev"),
                 output = golden_extract(r), description = "blended GEV, default control.bgev")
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
