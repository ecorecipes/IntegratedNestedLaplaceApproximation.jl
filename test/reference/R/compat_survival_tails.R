## Survival likelihoods in their tails, as deterministic R-INLA runs: R-INLA
## computes censored and truncated terms from log S(t) with the fork's fix
## 126 (https://github.com/ecorecipes/r-inla/tree/fix/126-survival-truncation-precision-loss),
## and lognormalsurv's from the exact normal distribution function with fix
## 127 (https://github.com/ecorecipes/r-inla/tree/fix/127-lognormalsurv-approximate-normal-cdf).
##
## * compat_survival_late_entry_{days,years}: recurrent events in calendar
##   time as counting-process intervals (start, stop], left-truncated at
##   start: Weibull PH with an iid frailty, so that patients with a large
##   frailty and many events enter their late intervals with S(start) far
##   below 1e-8. The same data in days (integers) and in years (days/365.25
##   to 6 significant digits): the same model up to that rounding (the
##   configurations are kept in days only, for size).
## * compat_survival_tails_{loglogistic,gamma,lognormal}: data from the model,
##   plus rows placed in the tails of their own distributions at the true
##   parameters: late entries at S(t0) = 1e-9, each then an event, censored,
##   interval-censored, left-censored or an event in a known interval; and a
##   long survivor, an early left-censoring and a late interval at 1e-3.
##
## Times are rounded to 6 significant digits (days: integers) and covariates
## to 4 decimals, so every input is exact in R-INLA's files.
source(file.path("test", "reference", "R", "golden_io.R"))

pc_frailty <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))

## Recurrent events in calendar time (days): cumulative hazard
## exp(-4.5 + 0.5 x + b) t^0.8 with b ~ N(0, 1.2^2), followed for 1096 days.
set.seed(1261)
n_id <- 40
x_id <- round(rnorm(n_id), 4)
b_id <- rnorm(n_id, sd = 1.2)
rows <- list()
for (i in seq_len(n_id)) {
    rate <- exp(-4.5 + 0.5 * x_id[i] + b_id[i])
    times <- numeric(0)
    total <- 0
    repeat {
        total <- total + rexp(1)
        t <- (total / rate)^(1 / 0.8)
        if (t >= 1096) break
        times <- c(times, t)
    }
    ## whole days, each interval at least a day long
    days <- integer(0)
    for (t in times) {
        day <- max(as.integer(ceiling(t)), if (length(days)) days[length(days)] + 1L else 1L)
        if (day >= 1096L) break
        days <- c(days, day)
    }
    start <- c(0L, days)
    stop <- c(days, 1096L)
    rows[[i]] <- data.frame(id = i, x = x_id[i], start = start, stop = stop,
                            event = c(rep(1L, length(days)), 0L))
}
d <- do.call(rbind, rows)
late_entry <- function(unit, scale) {
    dd <- data.frame(id = d$id, x = d$x, event = d$event,
                     start = if (scale == 1) d$start else signif(d$start / scale, 6),
                     stop = if (scale == 1) d$stop else signif(d$stop / scale, 6))
    resp <- inla.surv(dd$stop, dd$event, truncation = dd$start)
    r <- golden_inla(resp ~ 1 + x + f(id, model = "iid", hyper = pc_frailty), family = "weibullsurv",
                     data = list(resp = resp, x = dd$x, id = dd$id),
                     control.compute = list(dic = TRUE, waic = TRUE, config = unit == "days"))
    write_golden(paste0("compat_survival_late_entry_", unit),
                 inputs = list(data = as.list(dd),
                               formula = "inla.surv(stop, event, truncation = start) ~ 1 + x + f(id, model = \"iid\", hyper = pc.prec(1, 0.01))",
                               family = "weibullsurv", unit = unit),
                 output = golden_extract(r),
                 description = paste0("weibullsurv, recurrent events in calendar time (", unit,
                                      "), left-truncated intervals with an iid frailty: S(start) far below 1e-8"))
}
late_entry("days", 1)
late_entry("years", 365.25)

## A family's quantile functions at the true parameters (eta for each row):
## qupper(s, eta), the time at which S = s, and qlower(p, eta), at which F = p.
## The tail rows enter late, at S(t0) = 1e-9, and then die, are censored, or
## have their event in an interval or before a time, each with a conditional
## probability of about one half, so that they stay in the tail at the
## posterior mode; three more lie in the tails unconditionally (a long
## survivor, an early left-censoring and a late interval, at 1e-3: further
## out, they would pull the fit's shape towards them, and the late entries
## out of the tail).
tails_golden <- function(name, family, seed, eta_of, rmodel, qupper, qlower, description) {
    set.seed(seed)
    n <- 50
    x <- round(rnorm(n), 4)
    t <- rmodel(eta_of(x))
    cens <- runif(n, 0.5, 4) * exp(eta_of(0))
    bulk <- data.frame(x = x, event = as.integer(t <= cens), time = signif(pmin(t, cens), 6),
                       time2 = 0, truncation = 0)
    xt <- round(c(-0.5, 0.8, 0.3, -1.2, 0.6, -0.3, 1.1, 0.1), 4)
    eta <- eta_of(xt)
    up <- function(s, k) signif(qupper(s, eta[k]), 6)
    lo <- function(p, k) signif(qlower(p, eta[k]), 6)
    tails <- data.frame(
        x = xt,
        event = c(1, 0, 3, 2, 4, 0, 2, 3),
        time = c(up(5e-10, 1), up(5e-10, 2), up(8e-10, 3), up(5e-10, 4), up(5e-10, 5),
                 up(1e-3, 6), lo(1e-3, 7), up(1e-3, 8)),
        time2 = c(0, 0, up(3e-10, 3), 0, up(2e-10, 5), 0, 0, up(1e-4, 8)),
        truncation = c(up(1e-9, 1), up(1e-9, 2), up(1e-9, 3), up(1e-9, 4), up(1e-9, 5), 0, 0, 0))
    dd <- rbind(bulk, tails)
    resp <- inla.surv(dd$time, dd$event, dd$time2, truncation = dd$truncation)
    r <- golden_inla(resp ~ 1 + x, family = family, data = list(resp = resp, x = dd$x),
                     control.compute = list(dic = TRUE, waic = TRUE))
    write_golden(paste0("compat_survival_tails_", name),
                 inputs = list(data = as.list(dd), formula = "inla.surv(time, event, time2, truncation) ~ 1 + x",
                               family = family),
                 output = golden_extract(r), description = description)
}

## loglogisticsurv (variant 0): F = 1/(1 + exp(eta) t^-alpha), alpha = 3.
tails_golden("loglogistic", "loglogisticsurv", 1262, function(x) 0.5 + 0.8 * x,
             function(eta) { u <- runif(length(eta)); (exp(eta) / (1 / u - 1))^(1 / 3) },
             function(s, eta) (exp(eta) * (1 / s - 1))^(1 / 3),
             function(p, eta) (exp(eta) / (1 / p - 1))^(1 / 3),
             "loglogisticsurv with late entries at S(t0) = 1e-9 (an event, censored, an interval, left-censored, an event in a known interval) and three rows in the tails at 1e-3")

## gammasurv: mean exp(eta), shape 4.
tails_golden("gamma", "gammasurv", 1263, function(x) 0.3 + 0.5 * x,
             function(eta) rgamma(length(eta), shape = 4, scale = exp(eta) / 4),
             function(s, eta) qgamma(s, shape = 4, scale = exp(eta) / 4, lower.tail = FALSE),
             function(p, eta) qgamma(p, shape = 4, scale = exp(eta) / 4),
             "gammasurv with late entries at S(t0) = 1e-9 (an event, censored, an interval, left-censored, an event in a known interval) and three rows in the tails at 1e-3")

## lognormalsurv: log t ~ N(eta, 0.5^2).
tails_golden("lognormal", "lognormalsurv", 1264, function(x) 0.3 + 0.5 * x,
             function(eta) exp(eta + rnorm(length(eta), sd = 0.5)),
             function(s, eta) qlnorm(s, eta, 0.5, lower.tail = FALSE),
             function(p, eta) qlnorm(p, eta, 0.5),
             "lognormalsurv with late entries at S(t0) = 1e-9 (an event, censored, an interval, left-censored, an event in a known interval) and three rows in the tails at 1e-3")
