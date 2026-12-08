## UK drivers (Harvey & Durbin) as in compat_drivers.R, with the seasonal(12)
## effect scaled (scale.model = TRUE): R-INLA computes its scaling constant by
## factorising the structure plus a ridge under its constraints
## (GMRFLib_seasonal_scale), which keeps the rounding of the ridge's large
## variances that the constraints remove. Configurations and marginals are
## left out to keep the file small.
source(file.path("test", "reference", "R", "golden_io.R"))
drivers <- read.csv(file.path("vignettes", "30_seasonal_time_series", "drivers.csv"))
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
formula <- y ~ belt + f(trend, model = "rw2", scale.model = TRUE, hyper = pc) +
    f(seasonal, model = "seasonal", season.length = 12, scale.model = TRUE, hyper = pc)
r <- golden_inla(formula, family = "poisson", data = drivers,
                 control.predictor = list(compute = TRUE, link = 1))
out <- golden_extract(r)
out[c("configs", "marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar",
      "summary_linear_predictor", "summary_fitted_values", "joint_hyper")] <- NULL
out$mode$x <- NULL
write_golden("compat_seasonal_scaled",
             inputs = list(data = as.list(drivers), formula = deparse1(formula), family = "poisson"),
             output = out,
             description = "Poisson, belt + scaled rw2 trend + scaled seasonal(12), PC priors, 12 missing responses")
