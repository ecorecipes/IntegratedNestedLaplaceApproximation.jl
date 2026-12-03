## The stdgaussian and Cox goldens of likelihood_families_m15.R and
## coxph_strata.R (the same data) as deterministic R-INLA runs, for
## comparisons to the last bit: stdgaussian with scale and an iid group
## effect, coxph (rw1 baseline hazard, 15 intervals) and coxph with two strata.
## Inputs are exact in R-INLA's files (covariates to 4 decimals, responses and
## times to 6 significant digits).
source(file.path("test", "reference", "R", "golden_io.R"))

n <- 40
covariates <- function(seed, n = 40) {
    set.seed(seed)
    data.frame(x = round(rnorm(n), 4), g = rep(1:5, length.out = n))
}
group_effect <- c(-0.3, 0.2, 0.1, -0.1, 0.25)
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)

d <- covariates(401)
d$s <- round(runif(n, 0.5, 2), 4)
d$y <- signif(1 + 0.5 * d$x + group_effect[d$g] + rnorm(n) / sqrt(d$s), 6)
r <- golden_inla(y ~ 1 + x + f(g, model = "iid"), family = "stdgaussian", data = d, scale = s,
                 control.compute = criteria)
write_golden("compat_stdgaussian",
             inputs = list(data = as.list(d), formula = "y ~ 1 + x + f(g, model = \"iid\")", family = "stdgaussian"),
             output = golden_extract(r), description = "stdgaussian with scale and an iid group effect")

cox_golden <- function(name, d, description, ...) {
    resp <- inla.surv(d$time, d$event)
    data <- c(list(resp = resp), as.list(d[setdiff(names(d), c("time", "event", "truncation"))]))
    r <- golden_inla(resp ~ 1 + x, family = "coxph", data = data, control.compute = criteria, ...)
    write_golden(paste0("compat_", name),
                 inputs = list(data = as.list(d), formula = "inla.surv(time, event) ~ 1 + x", family = "coxph"),
                 output = golden_extract(r), description = description)
}

d <- covariates(428)
t <- rweibull(n, shape = 1.5, scale = exp(-(0.2 + 0.5 * d$x) / 1.5))
cens <- runif(n, 0.2, 2)
d$event <- as.integer(t <= cens)
d$time <- signif(pmin(t, cens), 6)
d$truncation <- rep(0, n)
cox_golden("coxph", d[c("x", "event", "time", "truncation")], "coxph (rw1 baseline hazard, 15 intervals)")

n <- 60
set.seed(20270602)
d <- data.frame(x = round(rnorm(n), 4), s = rep(1:2, length.out = n))
shape <- c(1.5, 0.8)[d$s]
t <- rweibull(n, shape = shape, scale = exp(-(0.2 + 0.5 * d$x) / shape))
cens <- runif(n, 0.2, 2)
d$event <- as.integer(t <= cens)
d$time <- signif(pmin(t, cens), 6)
cox_golden("coxph_strata", d, "coxph with two strata (rw1 baseline hazard per stratum)",
           control.hazard = list(strata.name = "s"))
