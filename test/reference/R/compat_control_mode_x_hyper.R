## control.mode = list(x = ...) without theta for a model with hyperparameters:
## R-INLA writes x but uses it only along with a θ (inla-parse.c:
## mode_use_mode = ntheta_file > 0), and computes no initial values when x is
## given (inla.c), so its Newton iterations start from zeros at the initial θ,
## as with compute.initial.values = FALSE. poisson_iid_rw1's model as
## deterministic runs, with x = the default fit's mode and with
## compute.initial.values = FALSE, which agree bit for bit.
source(file.path("test", "reference", "R", "golden_io.R"))

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "poisson_iid_rw1.json"))
d <- as.data.frame(g$inputs$data)
fit <- function(...) golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"), family = "poisson", E = E,
                                 data = d, ...)
xm <- fit()$mode$x
with_x <- fit(control.mode = list(x = xm))
no_initial <- fit(control.inla = list(compute.initial.values = FALSE))
stopifnot(identical(with_x$mode$theta, no_initial$mode$theta), identical(with_x$mlik, no_initial$mlik),
          identical(with_x$summary.random, no_initial$summary.random))
write_golden("compat_control_mode_x_hyper",
             inputs = list(data = as.list(d), x = xm),
             output = golden_extract(with_x),
             description = paste("poisson_iid_rw1's model with control.mode x (the default fit's mode) and no theta:",
                                 "x unused and no initial values, as with compute.initial.values = FALSE"))
