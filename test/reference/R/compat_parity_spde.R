## Bit-for-bit parity of INLACompat with R-INLA on an SPDE model fitted through
## inla.stack (deterministic runs, see test/reference/README.md): the SPDEtoy
## data, a Gaussian response with an intercept and a Matern field
## (inla.spde2.pcmatern) on fmesher's mesh, through the estimation stack, and
## through the estimation stack joined to prediction stacks at three points and
## on a 101 x 101 grid (control.predictor's A with rows without data). For each:
## the optimiser's trace, the mode and Hessian, the configurations, the
## summaries and both marginal likelihoods; for the predictions, the fitted
## values at the three points and at every tenth grid point in each direction.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE, safe = FALSE)
spdetoy <- read.csv(file.path("vignettes", "52_spde_intro", "spdetoy.csv"))
coords <- as.matrix(spdetoy[, c("s1", "s2")])
n <- nrow(spdetoy)
domain <- cbind(c(0, 1, 1, 0.7, 0), c(0, 0, 0.7, 1, 1))
mesh <- fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.092, 0.2))
spde <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(0.3, 0.5), prior.sigma = c(10, 0.01))
stk_est <- inla.stack(data = list(y = spdetoy$y), A = list(inla.spde.make.A(mesh, loc = coords), 1),
                      effects = list(i = 1:spde$n.spde, beta0 = rep(1, n)), tag = "est")
points <- rbind(c(0.1, 0.1), c(0.5, 0.55), c(0.7, 0.9))
grid <- fm_evaluator(mesh, xlim = c(0, 1), ylim = c(0, 1), dims = c(101, 101))
stk_points <- inla.stack(data = list(y = NA), A = list(inla.spde.make.A(mesh, loc = points), 1),
                         effects = list(i = 1:spde$n.spde, beta0 = rep(1, nrow(points))), tag = "points")
stk_grid <- inla.stack(data = list(y = NA), A = list(grid$proj$A, 1),
                       effects = list(i = 1:spde$n.spde, beta0 = rep(1, nrow(grid$lattice$loc))), tag = "grid")
stk <- inla.stack(stk_est, stk_points, stk_grid)
formula <- y ~ 0 + beta0 + f(i, model = spde)
fit <- function(stack) {
    r <- golden_inla(formula, data = inla.stack.data(stack),
                     control.predictor = list(A = inla.stack.A(stack), compute = TRUE))
    out <- golden_extract(r)
    out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar",
          "summary_linear_predictor", "summary_fitted_values", "joint_hyper")] <- NULL
    out$mode$x <- NULL
    keep <- c("theta", "log_posterior", "log_posterior_orig")
    out$configs <- list(max_log_posterior = out$configs$max_log_posterior,
                        config = lapply(out$configs$config, function(k) k[keep]))
    list(r = r, out = out)
}
estimation <- fit(stk_est)$out
prediction <- fit(stk)
thin <- which(rep(seq_len(101) %% 10 == 1, 101) & rep(seq_len(101) %% 10 == 1, each = 101))
fitted <- prediction$r$summary.fitted.values
prediction$out$summary_points <- golden_df(fitted[inla.stack.index(stk, "points")$data, ])
prediction$out$summary_grid <- golden_df(fitted[inla.stack.index(stk, "grid")$data[thin], ])
write_golden("compat_parity_spde",
             inputs = list(y = spdetoy$y, s1 = spdetoy$s1, s2 = spdetoy$s2,
                           mesh_loc = golden_matrix(mesh$loc[, 1:2]), mesh_tv = golden_matrix(mesh$graph$tv),
                           points = golden_matrix(points), grid_x = grid$x, grid_y = grid$y, grid_thin = thin),
             output = list(estimation = estimation, prediction = prediction$out),
             description = "SPDEtoy: Gaussian + spde2.pcmatern field through inla.stack, estimation and prediction")
