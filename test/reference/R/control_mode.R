## R-INLA's control.mode on poisson_iid_rw1's model and data (deterministic
## runs): a fit, then
##   control_mode_restart:   theta = the fit's mode + (0.5, -0.5), x = its mode,
##                           restart = TRUE (the optimiser starts there);
##   control_mode_theta:     theta = (1, 3) alone, restart = TRUE (the latent
##                           field starts at R-INLA's initial values);
##   control_mode_norestart: theta = (1.5, 2), restart = FALSE (no optimiser:
##                           the Hessian and the design at theta);
##   control_mode_fixed:     theta = (1.5, 2), fixed = TRUE (the
##                           hyperparameters known);
##   control_mode_result:    result = the fit, restart = FALSE.
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261125)
n <- 20
d <- data.frame(
    t = 1:n,
    g = rep(1:4, length.out = n),
    x = round(rnorm(n), 4),
    E = round(runif(n, 0.5, 2), 4)
)
eta <- 0.3 + 0.5 * d$x + c(-0.4, 0.1, 0.2, 0.1)[d$g] + sin(d$t / 3)
d$y <- rpois(n, d$E * exp(eta))
fit <- function(mode) {
    golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"), family = "poisson", E = E, data = d,
                control.mode = mode, control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE))
}
r0 <- fit(list())
cases <- list(
    restart = list(theta = r0$mode$theta + c(0.5, -0.5), x = r0$mode$x, restart = TRUE),
    theta = list(theta = c(1, 3), restart = TRUE),
    norestart = list(theta = c(1.5, 2), restart = FALSE),
    fixed = list(theta = c(1.5, 2), fixed = TRUE),
    result = list(result = r0, restart = FALSE)
)
for (name in names(cases)) {
    mode <- cases[[name]]
    r <- fit(mode)
    given <- if (is.null(mode$result)) mode else list(theta = r0$mode$theta, x = r0$mode$x, restart = mode$restart)
    write_golden(paste0("control_mode_", name),
                 inputs = list(data = as.list(d), theta = golden_vec(given$theta), x = golden_vec(given$x),
                               restart = isTRUE(given$restart), fixed = isTRUE(given$fixed),
                               result = !is.null(mode$result)),
                 output = golden_extract(r),
                 description = paste0("poisson_iid_rw1 with control.mode (", name, ")"))
}
