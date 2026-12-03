## control_mode_norestart (control_mode.R) without control.compute's criteria:
## theta = (1.5, 2), restart = FALSE on poisson_iid_rw1's model and data
## (deterministic run). With dic or po, R-INLA moves its theta mode to the
## best point evaluated, a design point here, before it computes the
## hyperparameters' marginals; without them the marginals stay at the
## design's centre.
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
r <- golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"), family = "poisson", E = E, data = d,
                 control.mode = list(theta = c(1.5, 2), restart = FALSE))
write_golden("control_mode_norestart_nocriteria",
             inputs = list(data = as.list(d), theta = golden_vec(c(1.5, 2)), restart = FALSE),
             output = golden_extract(r),
             description = "poisson_iid_rw1 with control.mode(theta = c(1.5, 2), restart = FALSE), no criteria")
