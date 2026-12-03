## The Weibull goldens of likelihood_families.R and likelihood_families_m15.R
## (the same data) as deterministic R-INLA runs, for comparisons to the last
## bit: variants 0 and 1, weibullsurv with right censoring and truncation,
## and the quantile link. Responses are rounded to 6 significant digits and
## covariates to 4 decimals, so every input is exact in R-INLA's files.
source(file.path("test", "reference", "R", "golden_io.R"))

n <- 40
covariates <- function(seed) {
    set.seed(seed)
    data.frame(x = round(rnorm(n), 4), g = rep(1:5, length.out = n))
}
compat_golden <- function(name, formula, family, d, description, ...) {
    r <- golden_inla(formula, family = family, data = d,
                     control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE), ...)
    write_golden(paste0("compat_", name),
                 inputs = list(data = as.list(d), formula = deparse(formula), family = family),
                 output = golden_extract(r), description = description)
}

d <- covariates(309)
lambda <- exp(-0.2 + 0.4 * d$x)
d$y <- signif((rexp(n) / lambda)^(1 / 1.5), 6)
compat_golden("weibull", y ~ 1 + x, "weibull", d, "weibull variant 0, alpha = 1.5")

d <- covariates(310)
d$y <- signif(rweibull(n, shape = 1.3, scale = 1 / exp(0.3 + 0.4 * d$x)), 6)
compat_golden("weibull_variant1", y ~ 1 + x, "weibull", d, "weibull variant 1, alpha = 1.3",
              control.family = list(variant = 1))

d <- covariates(409)
lambda <- exp(-0.2 + 0.4 * d$x)
d$y <- signif((rexp(n) / lambda)^(1 / 1.5), 6)
compat_golden("weibull_quantile", y ~ 1 + x, "weibull", d, "weibull variant 0 with the quantile link (alpha = 0.5)",
              control.family = list(control.link = list(model = "quantile", quantile = 0.5)))

## weibullsurv, right censoring and left truncation.
d <- covariates(320)
t <- (rexp(n) / exp(-0.3 + 0.5 * d$x))^(1 / 2)
cens <- runif(n, 0.3, 2.5)
d$event <- as.integer(t <= cens)
d$time <- signif(pmin(t, cens), 6)
d$truncation <- ifelse(seq_len(n) %% 5 == 0, signif(0.2 * d$time, 6), 0)
resp <- inla.surv(d$time, d$event, truncation = d$truncation)
r <- golden_inla(resp ~ 1 + x, family = "weibullsurv", data = list(resp = resp, x = d$x),
                 control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE))
write_golden("compat_weibullsurv",
             inputs = list(data = as.list(d), formula = "inla.surv(time, event, time2, truncation) ~ 1 + x",
                           family = "weibullsurv"),
             output = golden_extract(r), description = "weibullsurv: right censoring and truncation")
