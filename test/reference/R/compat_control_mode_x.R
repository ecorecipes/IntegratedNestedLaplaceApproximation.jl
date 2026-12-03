## control.mode = list(x = ...) for a model without hyperparameters
## (R-INLA's fix/079-control-mode-x-without-theta): R-INLA reads x only along with a θ
## (inla-parse.c: mode_use_mode = ntheta_file > 0) and computes no initial
## values when x is given, so its Newton iterations start from zeros. A
## Poisson regression as deterministic runs: by default, with x = the default
## fit's mode, and with compute.initial.values = FALSE, each with the Newton
## iterations of its log (control.inla's verbose: "iteration k error e",
## the error to 4 digits).
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(1)
n <- 50
d <- data.frame(y = rpois(n, exp(5 + 0.3 * rnorm(n))), x = rnorm(n))
newton <- function(r) {
    lines <- grep("iteration [0-9]+ error", r$logfile, value = TRUE)
    list(iteration = as.integer(sub(".*iteration ([0-9]+) error.*", "\\1", lines)),
         error = as.numeric(sub(".*error ", "", lines)))
}
fit <- function(...) {
    r <- golden_inla(y ~ 1 + x, family = "poisson", data = d, ...)
    out <- golden_extract(r)
    out$newton <- newton(r)
    list(r = r, out = out)
}
default <- fit(control.inla = list(verbose = TRUE))
xm <- default$r$mode$x
with_x <- fit(control.inla = list(verbose = TRUE), control.mode = list(x = xm))
no_initial <- fit(control.inla = list(verbose = TRUE, compute.initial.values = FALSE))
write_golden("compat_control_mode_x",
             inputs = list(data = as.list(d), x = xm),
             output = list(default = default$out, x = with_x$out, no_initial = no_initial$out),
             description = paste("Poisson regression without hyperparameters: default, control.mode x = the mode",
                                 "(ignored by R-INLA) and compute.initial.values = FALSE, with their Newton iterations"))
