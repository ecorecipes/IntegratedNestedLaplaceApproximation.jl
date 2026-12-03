## inla()'s `selection`: R-INLA's joint approximation of selected latent
## nodes (r$selection: the means, covariance matrix, skewnesses, skew-normal
## parameters and the mixture's moments) with inla.tjmarginal,
## inla.1djmarginal, its summary(), inla.rjmarginal (with and without
## constraints) and inla.rjmarginal.eval, for test/frontend/test_selection.jl.
##
## Three fits (deterministic, TAUCS): a Gaussian model with fixed effects
## only, whose selected means barely move with θ (skewness near zero, so that
## inla.rjmarginal's draws are Gaussian); a Poisson model with an rw1, a
## user's linear combination and a selection whose indices are out of order
## (skewnesses up to 0.06); and a Poisson model whose rw1 precision is poorly
## identified, so that the selected nodes' skewnesses (about 4) exceed the
## skew-normal's and are clamped to 0.99, where sn::qsn's Newton iteration
## fails at inla.1djmarginal's tail probabilities, and R-INLA with the fixes
## falls back on sn's bracketing solver (fix/099-jmarginal-qsn-convergence; errors are recorded).
## R's random draws are not reproducible in Julia, nor from run to run
## (inla.qsample's seed comes from /dev/urandom): the golden keeps their
## first 200 (with log densities) and the moments of 4000.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(sn))

set.seed(20261130)
n <- 40
gaussian <- data.frame(x = round(rnorm(n), 3), xx = round(3 + rnorm(n), 3))
gaussian$y <- round(1 + gaussian$x + gaussian$xx + rnorm(n), 3)

m <- 60
extreme <- data.frame(x = round(rnorm(m), 3), t = rep(1:12, 5), E = round(runif(m, 0.5, 2), 2))
extreme$y <- rpois(m, extreme$E * exp(0.2 + 0.4 * extreme$x + sin(extreme$t / 2) / 2))

set.seed(20261201)
m <- 120
poisson <- data.frame(x = round(rnorm(m), 3), t = rep(1:12, 10), E = round(runif(m, 0.5, 2), 2))
poisson$y <- rpois(m, poisson$E * exp(0.2 + 0.4 * poisson$x + sin(poisson$t / 2)))

joint <- function(s) {
    list(names = s$names, mean = golden_vec(s$mean), cov_matrix = golden_matrix(s$cov.matrix),
         skewness = golden_vec(s$skewness),
         sn_par = list(xi = golden_vec(s$marginal.sn.par$xi), omega = golden_vec(s$marginal.sn.par$omega),
                       alpha = golden_vec(s$marginal.sn.par$alpha)),
         moments = lapply(s$.private$moments, golden_vec))
}
## R's 1-D marginals and summary, or the error sn::qsn raises.
or_error <- function(expr) tryCatch(expr, error = function(e) list(error = conditionMessage(e)))
marginals_1d <- function(s) or_error(lapply(inla.1djmarginal(s), function(xy) list(x = xy[, "x"], y = xy[, "y"])))
skewness <- function(z) mean((z - mean(z))^3) / mean((z - mean(z))^2)^1.5
draws <- function(s, n = 4000, keep = 200) {
    list(samples = golden_matrix(s$samples[, 1:keep]), log_density = golden_vec(s$log.density[1:keep]),
         names = rownames(s$samples), mean = golden_vec(rowMeans(s$samples)),
         cov = golden_matrix(cov(t(s$samples))), skewness = golden_vec(apply(s$samples, 1, skewness)), n = n)
}

selection_fit <- function(...) {
    r <- golden_inla(...)
    out <- golden_extract(r)
    out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar")] <- NULL
    out$lincomb_names <- rownames(r$summary.lincomb.derived)
    if (!is.null(r$misc$lincomb.derived.covariance.matrix)) {
        out$lincomb_covariance <- golden_matrix(r$misc$lincomb.derived.covariance.matrix)
    }
    out$selection <- joint(r$selection)
    out$marginals_1d <- marginals_1d(r)
    out$summary <- or_error(golden_df(as.data.frame(summary(r$selection)$matrix)))
    list(fit = r, out = out)
}

## The Gaussian model, selected in another order than the formula's.
g <- selection_fit(y ~ 1 + x + xx, data = gaussian, selection = list(xx = 1, x = 1, "(Intercept)" = 1))
A <- rbind(c(1, -1, 0), c(0.5, 0.5, 2))
t1 <- inla.tjmarginal(g$fit, A)
g$out$transformed <- list(A = golden_matrix(A), joint = joint(t1), names = t1$names, marginals_1d = marginals_1d(t1))
set.seed(1)
s <- inla.rjmarginal(4000, g$fit)
g$out$draws <- draws(s)
g$out$eval <- golden_matrix(inla.rjmarginal.eval(function() c(x, Intercept, xx[1] - x), s)[, 1:20])
constr <- list(A = matrix(c(1, 1, 0), nrow = 1), e = 2)
set.seed(2)
g$out$constrained <- c(list(A = golden_matrix(constr$A), e = constr$e),
                       draws(inla.rjmarginal(4000, g$fit, constr = constr)))

## The Poisson model with an rw1, a user's linear combination and a selection
## of the rw1's nodes out of order.
lc <- inla.make.lincomb("(Intercept)" = 1, t = c(rep(NA, 5), 1, rep(NA, 6)))
names(lc) <- "lc1"
p <- selection_fit(y ~ 1 + x + f(t, model = "rw1"), family = "poisson", E = E, data = poisson, lincomb = lc,
                   selection = list(t = c(5, 2, 9), x = 1))
B <- matrix(c(1, 0, 0, 1, 0, 1, -1, 0), nrow = 2, byrow = TRUE, dimnames = list(c("a", "b"), NULL))
t2 <- inla.tjmarginal(p$fit, B)
p$out$transformed <- list(A = golden_matrix(B), joint = joint(t2), names = t2$names, marginals_1d = marginals_1d(t2))
set.seed(3)
p$out$draws <- draws(inla.rjmarginal(4000, p$fit))

## The poorly identified rw1: skewnesses beyond the skew-normal's.
e <- selection_fit(y ~ 1 + x + f(t, model = "rw1"), family = "poisson", E = E, data = extreme,
                   selection = list(t = c(5, 2, 9), x = 1))
t3 <- inla.tjmarginal(e$fit, B)
e$out$transformed <- list(A = golden_matrix(B), joint = joint(t3), names = t3$names, marginals_1d = marginals_1d(t3))

write_golden("selection",
             inputs = list(gaussian = list(x = gaussian$x, xx = gaussian$xx, y = gaussian$y),
                           poisson = list(x = poisson$x, t = poisson$t, E = poisson$E, y = poisson$y),
                           extreme = list(x = extreme$x, t = extreme$t, E = extreme$E, y = extreme$y)),
             output = list(gaussian = g$out, poisson = p$out, extreme = e$out),
             description = "inla()'s selection: the joint approximation, tjmarginal, 1djmarginal, summary, rjmarginal")
