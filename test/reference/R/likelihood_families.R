## Observation families beyond Gaussian/Poisson/binomial (M10): count,
## continuous, zero-inflated and survival families, each with an intercept, a
## covariate and (for some) an iid group effect. One golden file per model,
## named family_<name>. Continuous responses are rounded to 6 significant
## digits and covariates to 4 decimals, so every input is exact in R-INLA's
## 7-digit files.
source(file.path("test", "reference", "R", "golden_io.R"))

n <- 40
covariates <- function(seed) {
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

## Negative binomial: E, an iid group effect, variant 0 (size n).
d <- covariates(301)
d$E <- round(runif(n, 0.5, 2), 4)
d$y <- rnbinom(n, size = 3, mu = d$E * exp(0.5 + 0.4 * d$x + group_effect[d$g]))
family_golden("nbinomial", y ~ 1 + x + f(g, model = "iid"), "nbinomial", d,
              "nbinomial (variant 0) with E, covariate and iid group effect", E = E)

## Negative binomial, variant 2: size = scale * n.
d <- covariates(302)
d$s <- round(runif(n, 0.5, 2), 4)
d$y <- rnbinom(n, size = 4 * d$s, mu = exp(1 + 0.5 * d$x))
family_golden("nbinomial_variant2", y ~ 1 + x, "nbinomial", d,
              "nbinomial variant 2 (size scaled by `scale`)", scale = s,
              control.family = list(variant = 2))

## Gamma with scale: shape s*phi, mean exp(eta).
d <- covariates(303)
d$s <- round(runif(n, 0.5, 2), 4)
mu <- exp(0.3 + 0.5 * d$x)
d$y <- signif(rgamma(n, shape = 6 * d$s, rate = 6 * d$s / mu), 6)
family_golden("gamma", y ~ 1 + x, "gamma", d, "gamma with scale", scale = s)

## Beta, logit link.
d <- covariates(304)
mu <- plogis(0.2 + 0.6 * d$x + group_effect[d$g])
d$y <- signif(pmin(pmax(rbeta(n, 15 * mu, 15 * (1 - mu)), 1e-4), 1 - 1e-4), 6)
family_golden("beta", y ~ 1 + x + f(g, model = "iid"), "beta", d, "beta (logit) with an iid group effect")

## Beta-binomial, logit link.
d <- covariates(305)
d$Ntrials <- sample(5:20, n, replace = TRUE)
p <- plogis(-0.3 + 0.5 * d$x)
rho <- 0.2
d$y <- rbinom(n, d$Ntrials, rbeta(n, p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho))
family_golden("betabinomial", y ~ 1 + x, "betabinomial", d, "betabinomial with Ntrials", Ntrials = Ntrials)

## Student-t (identity link), heavy tails.
d <- covariates(306)
d$y <- signif(1 + 0.5 * d$x + 0.4 * rt(n, df = 6), 6)
family_golden("t", y ~ 1 + x, "t", d, "Student-t with dof around 6")

## Log-normal.
d <- covariates(307)
d$y <- signif(exp(0.5 + 0.3 * d$x + group_effect[d$g] + rnorm(n, sd = 0.5)), 6)
family_golden("lognormal", y ~ 1 + x + f(g, model = "iid"), "lognormal", d, "lognormal with an iid group effect")

## Exponential.
d <- covariates(308)
d$y <- signif(rexp(n, rate = exp(-0.5 + 0.3 * d$x)), 6)
family_golden("exponential", y ~ 1 + x, "exponential", d, "exponential (rate exp(eta))")

## Weibull, variant 0 (hazard lambda * y^alpha) and variant 1 ((lambda*y)^alpha).
d <- covariates(309)
lambda <- exp(-0.2 + 0.4 * d$x)
d$y <- signif((rexp(n) / lambda)^(1 / 1.5), 6)
family_golden("weibull", y ~ 1 + x, "weibull", d, "weibull variant 0, alpha = 1.5")

d <- covariates(310)
d$y <- signif(rweibull(n, shape = 1.3, scale = 1 / exp(0.3 + 0.4 * d$x)), 6)
family_golden("weibull_variant1", y ~ 1 + x, "weibull", d, "weibull variant 1, alpha = 1.3",
              control.family = list(variant = 1))

## Log-logistic, variant 0 (F = 1/(1 + lambda y^-alpha)) and variant 1.
d <- covariates(311)
u <- runif(n)
d$y <- signif((exp(0.2 + 0.5 * d$x) / (1 / u - 1))^(1 / 2.5), 6)
family_golden("loglogistic", y ~ 1 + x, "loglogistic", d, "loglogistic variant 0, alpha = 2.5")

d <- covariates(312)
u <- runif(n)
d$y <- signif(exp(-(0.1 + 0.5 * d$x)) * (u / (1 - u))^(1 / 3), 6)
family_golden("loglogistic_variant1", y ~ 1 + x, "loglogistic", d, "loglogistic variant 1, alpha = 3",
              control.family = list(variant = 1))

## Zero-inflated Poisson, binomial and negative binomial, types 0 (hurdle)
## and 1 (mixture), with probability of a structural zero 0.3.
rtrunc <- function(r) { repeat { k <- r(); if (k > 0) return(k) } }
zero_inflated <- function(name, base, type, seed, ...) {
    d <- covariates(seed)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$Ntrials <- sample(4:12, n, replace = TRUE)
    eta <- 0.4 + 0.5 * d$x
    draw <- switch(base,
        poisson = function(i) rpois(1, d$E[i] * exp(eta[i])),
        binomial = function(i) rbinom(1, d$Ntrials[i], plogis(eta[i] - 0.4)),
        nbinomial = function(i) rnbinom(1, size = 4, mu = d$E[i] * exp(eta[i])))
    d$y <- sapply(seq_len(n), function(i) {
        if (runif(1) < 0.3) 0 else if (type == 0) rtrunc(function() draw(i)) else draw(i)
    })
    family <- paste0("zeroinflated", base, type)
    args <- if (base == "binomial") list(Ntrials = d$Ntrials) else list(E = d$E)
    r <- do.call(golden_inla, c(list(y ~ 1 + x, family = family, data = d), args))
    write_golden(paste0("family_", family),
                 inputs = list(data = as.list(d), formula = "y ~ 1 + x", family = family),
                 output = golden_extract(r), description = paste("zero-inflated", base, "type", type))
}
zero_inflated("zip0", "poisson", 0, 313)
zero_inflated("zip1", "poisson", 1, 314)
zero_inflated("zib0", "binomial", 0, 315)
zero_inflated("zib1", "binomial", 1, 316)
zero_inflated("zinb0", "nbinomial", 0, 317)
zero_inflated("zinb1", "nbinomial", 1, 318)

## Survival families with inla.surv responses: exact, right-, left- and
## interval-censored times, and left truncation.
survival_golden <- function(name, family, d, description, ...) {
    resp <- if (is.null(d$time2)) inla.surv(d$time, d$event, truncation = d$truncation)
            else inla.surv(d$time, d$event, d$time2, truncation = d$truncation)
    dd <- list(resp = resp, x = d$x)
    r <- golden_inla(resp ~ 1 + x, family = family, data = dd, ...)
    write_golden(paste0("family_", name),
                 inputs = list(data = as.list(d), formula = "inla.surv(time, event, time2, truncation) ~ 1 + x",
                               family = family),
                 output = golden_extract(r), description = description)
}

## Weibull (variant 0), right censoring and left truncation.
d <- covariates(320)
t <- (rexp(n) / exp(-0.3 + 0.5 * d$x))^(1 / 2)
cens <- runif(n, 0.3, 2.5)
d$event <- as.integer(t <= cens)
d$time <- signif(pmin(t, cens), 6)
d$truncation <- ifelse(seq_len(n) %% 5 == 0, signif(0.2 * d$time, 6), 0)
survival_golden("weibullsurv", "weibullsurv", d, "weibullsurv: right censoring and truncation")

## Exponential: all five event types.
d <- covariates(321)
t <- rexp(n, exp(-0.2 + 0.4 * d$x))
d$event <- rep(c(1, 0, 2, 3, 4), length.out = n)
d$time <- signif(ifelse(d$event == 3, 0.7 * t, t), 6)
d$time2 <- ifelse(d$event %in% c(3, 4), signif(1.5 * t + 0.1, 6), 0)
d$truncation <- ifelse(d$event == 4, signif(0.5 * t, 6), 0)
survival_golden("exponentialsurv", "exponentialsurv", d,
                "exponentialsurv: exact, right, left, interval and in-interval events")

## Log-normal and log-logistic, right censoring.
d <- covariates(322)
t <- exp(0.2 + 0.4 * d$x + rnorm(n, sd = 0.6))
cens <- runif(n, 0.5, 4)
d$event <- as.integer(t <= cens)
d$time <- signif(pmin(t, cens), 6)
d$truncation <- rep(0, n)
survival_golden("lognormalsurv", "lognormalsurv", d, "lognormalsurv: right censoring")

d <- covariates(323)
u <- runif(n)
t <- (exp(0.3 + 0.4 * d$x) / (1 / u - 1))^(1 / 2)
cens <- runif(n, 0.5, 4)
d$event <- as.integer(t <= cens)
d$time <- signif(pmin(t, cens), 6)
d$truncation <- rep(0, n)
survival_golden("loglogisticsurv", "loglogisticsurv", d, "loglogisticsurv: right censoring")

## Gamma, right censoring.
d <- covariates(324)
t <- rgamma(n, shape = 3, rate = 3 / exp(0.2 + 0.3 * d$x))
cens <- runif(n, 0.5, 3)
d$event <- as.integer(t <= cens)
d$time <- signif(pmin(t, cens), 6)
d$truncation <- rep(0, n)
survival_golden("gammasurv", "gammasurv", d, "gammasurv: right censoring")
