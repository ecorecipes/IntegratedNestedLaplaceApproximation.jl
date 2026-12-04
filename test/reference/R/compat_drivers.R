## UK drivers (Harvey & Durbin): Poisson counts with a seat-belt effect, a
## scaled rw2 trend and a seasonal(12) effect, both with PC priors; the last
## 12 months are missing. R-INLA's optimiser trace from its initial values,
## for the INLACompat path tests. Configurations and marginals are
## left out to keep the file small.
source(file.path("test", "reference", "R", "golden_io.R"))
drivers <- read.csv(file.path("vignettes", "30_seasonal_time_series", "drivers.csv"))
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
formula <- y ~ belt + f(trend, model = "rw2", scale.model = TRUE, hyper = pc) +
    f(seasonal, model = "seasonal", season.length = 12, hyper = pc)
r <- golden_inla(formula, family = "poisson", data = drivers,
                 control.predictor = list(compute = TRUE, link = 1))
out <- golden_extract(r)
out[c("configs", "marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar",
      "summary_linear_predictor", "summary_fitted_values", "joint_hyper")] <- NULL
out$mode$x <- NULL
write_golden("compat_drivers",
             inputs = list(data = as.list(drivers), formula = deparse1(formula), family = "poisson"),
             output = out,
             description = "Poisson, belt + scaled rw2 trend + seasonal(12), PC priors, 12 missing responses")
