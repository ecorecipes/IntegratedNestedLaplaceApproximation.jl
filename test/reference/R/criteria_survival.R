## Model criteria (DIC, WAIC, CPO/PIT, PO, deviance residuals) for survival
## families with inla.surv responses. R-INLA's survival log-likelihoods have
## no CDF, so PIT is 0 and residual signs come from the log-likelihood's slope.
##   criteria_weibullsurv:     right censoring and left truncation, iid groups;
##   criteria_exponentialsurv: exact, right-, left-, interval-censored and
##                             in-interval events.
source(file.path("test", "reference", "R", "golden_io.R"))

criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE, po = TRUE, residuals = TRUE)

survival_criteria <- function(name, family, d, formula, description) {
    resp <- if (is.null(d$time2)) inla.surv(d$time, d$event, truncation = d$truncation)
            else inla.surv(d$time, d$event, d$time2, truncation = d$truncation)
    dd <- c(list(resp = resp), d[setdiff(names(d), c("time", "event", "time2", "truncation"))])
    r <- golden_inla(formula, family = family, data = dd, control.compute = criteria)
    write_golden(paste0("criteria_", name),
                 inputs = list(data = as.list(d), formula = deparse(formula), family = family),
                 output = golden_extract(r), description = description)
}

set.seed(20270601)
n <- 40
d <- data.frame(x = round(rnorm(n), 4), g = rep(1:5, length.out = n))
u <- c(-0.3, 0.2, 0.1, -0.1, 0.25)
t <- (rexp(n) / exp(-0.3 + 0.5 * d$x + u[d$g]))^(1 / 1.5)
cens <- runif(n, 0.3, 2.5)
d$event <- as.integer(t <= cens)
d$time <- signif(pmin(t, cens), 6)
d$truncation <- ifelse(seq_len(n) %% 5 == 0, signif(0.2 * d$time, 6), 0)
survival_criteria("weibullsurv", "weibullsurv", d, resp ~ 1 + x + f(g, model = "iid"),
                  "weibullsurv with right censoring, truncation and iid groups; DIC, WAIC, CPO, PO, residuals")

set.seed(20270602)
d <- data.frame(x = round(rnorm(n), 4))
t <- rexp(n, exp(-0.2 + 0.4 * d$x))
d$event <- rep(c(1, 0, 2, 3, 4), length.out = n)
d$time <- signif(ifelse(d$event == 3, 0.7 * t, t), 6)
d$time2 <- ifelse(d$event %in% c(3, 4), signif(1.5 * t + 0.1, 6), 0)
d$truncation <- ifelse(d$event == 4, signif(0.5 * t, 6), 0)
survival_criteria("exponentialsurv", "exponentialsurv", d, resp ~ 1 + x,
                  "exponentialsurv with all event types; DIC, WAIC, CPO, PO, residuals")
