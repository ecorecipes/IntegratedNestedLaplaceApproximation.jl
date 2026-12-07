## compat_newton_floor: the Newton iterations for the latent mode with a tolerance below their rounding floor
## (R-INLA bug 134, docs/src/upstream_fixes.md). R-INLA with the fixes stops them at the floor, where their steps
## no longer shrink; official R-INLA ends them as diverging and keeps its trust region's damped approximation.
##   tolerance_1e14, tolerance_1e16: poisson_iid_rw1's model and data (20 counts) with control.inla's
##     tolerance.step 1e-14 and 1e-16, below its floor of about 1e-13 (the official program: log marginal
##     likelihoods of about -60 and -174, for -52.3);
##   fit, rerun: a linear trend and an rw2 on the same 100 times (Poisson counts), whose Newton steps settle at
##     about 1e-9 (the rw2's null space holds the trend), and inla.rerun() of the fit, which asks for 1e-10.
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261206)

compat_extract <- function(r) {
    g <- golden_extract(r)
    g$marginals_random <- NULL
    g$configs$config <- lapply(g$configs$config, function(k)
        k[intersect(names(k), c("theta", "log_posterior", "log_posterior_orig", "mean"))])
    g$opt_directions <- golden_matrix(r$misc$opt.directions)
    g
}

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "poisson_iid_rw1.json"))
d <- as.data.frame(g$inputs$data)
small <- lapply(c(1e-14, 1e-16), function(ts)
    golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"), family = "poisson", E = E, data = d,
                control.inla = list(tolerance.step = ts)))

n <- 100
trend <- data.frame(t = 1:n, z = 1:n - n / 2)
trend$y <- rpois(n, exp(1 + 0.5 * sin(2 * pi * trend$t / n) + 2 * trend$z / n))
fit <- golden_inla(y ~ 1 + z + f(t, model = "rw2"), family = "poisson", data = trend)
rerun <- INLA::inla.rerun(fit)
if (!identical(rerun$mlik, INLA::inla.rerun(fit)$mlik)) stop("inla.rerun is not deterministic")

write_golden("compat_newton_floor",
             inputs = list(data = as.list(d), tolerance_step = c(1e-14, 1e-16), trend = as.list(trend),
                           mode_theta = fit$mode$theta, mode_x = fit$mode$x,
                           opt_directions = golden_matrix(fit$misc$opt.directions)),
             output = list(tolerance_1e14 = compat_extract(small[[1]]), tolerance_1e16 = compat_extract(small[[2]]),
                           fit = compat_extract(fit), rerun = compat_extract(rerun)),
             description = paste("Newton tolerances below the rounding floor (R-INLA bug 134): poisson_iid_rw1's model",
                                 "with tolerance.step 1e-14 and 1e-16, and inla.rerun of a linear trend and an rw2",
                                 "on the same times"))
