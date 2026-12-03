## coxph with strata: a separate rw1 baseline hazard per stratum (replicates
## of the hazard model), control.hazard = list(strata.name = "s"). Inputs are
## exact in R-INLA's 7-digit files (covariates to 4 decimals, times to 6
## significant digits).
source(file.path("test", "reference", "R", "golden_io.R"))

n <- 60
set.seed(20270602)
d <- data.frame(x = round(rnorm(n), 4), s = rep(1:2, length.out = n))
shape <- c(1.5, 0.8)[d$s]
t <- rweibull(n, shape = shape, scale = exp(-(0.2 + 0.5 * d$x) / shape))
cens <- runif(n, 0.2, 2)
d$event <- as.integer(t <= cens)
d$time <- signif(pmin(t, cens), 6)
resp <- inla.surv(d$time, d$event)
data <- list(resp = resp, x = d$x, s = d$s)
r <- golden_inla(resp ~ 1 + x, family = "coxph", data = data, control.hazard = list(strata.name = "s"))
cph <- inla.coxph(resp ~ 1 + x, data = data, control.hazard = list(strata.name = "s"))
write_golden("coxph_strata",
             inputs = list(data = as.list(d), formula = "inla.surv(time, event) ~ 1 + x", family = "coxph",
                           strata = "s",
                           expanded = as.list(cph$data[, c("y..coxph", "E..coxph", "expand..coxph",
                                                           "baseline.hazard", "s")]),
                           cutpoints = cph$data.list$baseline.hazard.values),
             output = golden_extract(r), description = "coxph with two strata (rw1 baseline hazard per stratum)")
