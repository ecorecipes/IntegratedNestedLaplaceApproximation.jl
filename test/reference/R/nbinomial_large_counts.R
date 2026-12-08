## nbinomial_large_counts: negative binomial counts in the thousands, as deterministic R-INLA runs (R-INLA
## bug 136, docs/src/upstream_fixes.md). R-INLA takes the likelihoods' curvatures by five-point differences,
## which multiply the rounding of the log-likelihood's values by 16/(3 step^2). The negative binomial's terms
## are each about y |eta|, its curvature about the size, and with the default step of 1e-4 log pi(theta | y)
## varied by about 1e-3 between evaluations at the same theta. R-INLA with the fork's fix 136
## (https://github.com/ecorecipes/r-inla/tree/fix/136-likelihood-derivative-step-rounding-noise) takes a step
## of 1e-3.
##   at_mode, starts: 300 counts (an iid effect of 30 groups, mean exp(8), size 2) at fixed hyperparameters,
##     the Newton iterations started at the mode of a first fit (at_mode) and at 1e-9, 2e-9 and 3e-9 from it
##     (control.mode's x), whose log marginal likelihoods differ by the noise that remains;
##   free: the same model with its hyperparameters estimated.
##
## Usage (from the package root):
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript test/reference/R/nbinomial_large_counts.R
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(1)
g <- rep(1:30, each = 10)
u <- rnorm(30, sd = 0.5)
d <- data.frame(y = rnbinom(length(g), size = 2, mu = exp(8 + u[g])), g = g)
theta <- c(log(2), log(4))
formula <- y ~ 1 + f(g, model = "iid")

at_theta <- function(x = NULL) {
    golden_inla(formula, family = "nbinomial", data = d,
                control.mode = list(theta = theta, x = x, fixed = TRUE))
}
mode_fit <- at_theta()
x0 <- mode_fit$mode$x
starts <- lapply(1:3, function(k) at_theta(x0 + k * 1e-9))
free <- golden_inla(formula, family = "nbinomial", data = d)

start_extract <- function(r) {
    list(mlik = r$mlik[, 1], mode_x = r$mode$x, summary_fixed = golden_df(r$summary.fixed),
         rerun_noise = attr(r, "rerun_noise"))
}
write_golden("nbinomial_large_counts",
             inputs = list(data = as.list(d), theta = theta, mode_x = x0, offsets = (1:3) * 1e-9),
             output = list(at_mode = golden_extract(mode_fit), starts = lapply(starts, start_extract),
                           free = golden_extract(free)),
             description = paste("negative binomial counts in the thousands (R-INLA bug 136): at fixed",
                                 "hyperparameters from the mode and three starts 1e-9 to 3e-9 from it, and free"))
