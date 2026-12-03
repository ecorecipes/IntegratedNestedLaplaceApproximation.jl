## R-INLA's inla.spde2.result: marginals of the linear combinations BLC of an
## spde2 model's hyperparameters (theta, log tau, log kappa, log nominal
## variance and range), computed by the inla program (spde2.c,
## inla_spde2_userfunc2), and their exp-transformed marginals.
##   spde_result_matern:   Gaussian data, inla.spde2.matern on a 2-D mesh;
##   spde_result_pcmatern: Gaussian data, inla.spde2.pcmatern on a 2-D mesh;
##   spde_result_1d:       Gaussian data, inla.spde2.matern on a 1-D mesh.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261202)

trim <- function(out) {
    out$marginals_random <- NULL
    out$configs <- NULL
    out
}

spde_outputs <- function(r, spde) {
    res <- inla.spde2.result(r, "field", spde, do.transform = TRUE)
    z <- function(m) unlist(inla.zmarginal(m[[1]], silent = TRUE))
    list(blc_names = rownames(spde$param.inla$BLC),
         BLC = golden_matrix(spde$param.inla$BLC),
         summary_blc = golden_df(r$summary.spde2.blc$field),
         marginals_blc = golden_marginals(r$marginals.spde2.blc$field),
         marginals_variance_nominal = golden_marginals(res$marginals.variance.nominal),
         marginals_range_nominal = golden_marginals(res$marginals.range.nominal),
         zmarginal = list(tau = z(res$marginals.tau), kappa = z(res$marginals.kappa),
                          variance_nominal = z(res$marginals.variance.nominal),
                          range_nominal = z(res$marginals.range.nominal)))
}

## Two dimensions.
boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.25, 0.5), offset = c(0.1, 0.3))
field <- function(s) sin(3 * s[, 1]) * cos(2 * s[, 2])
n <- 60
obs <- matrix(round(runif(2 * n), 3), n, 2)
y <- round(1 + field(obs) + rnorm(n, sd = 0.2), 4)
A <- fm_basis(mesh, obs)
inputs <- list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
               sx = obs[, 1], sy = obs[, 2], y = y)

spde <- inla.spde2.matern(mesh, alpha = 2)
r1 <- golden_inla(y ~ 1 + f(field, model = spde), data = list(y = y, field = seq_len(mesh$n)),
                  family = "gaussian", control.predictor = list(A = A))
write_golden("spde_result_matern", inputs = inputs,
             output = c(trim(golden_extract(r1)), list(spde_result = spde_outputs(r1, spde))),
             description = "inla.spde2.result of an inla.spde2.matern field (Gaussian data)")

spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
r2 <- golden_inla(y ~ 1 + f(field, model = spde), data = list(y = y, field = seq_len(mesh$n)),
                  family = "gaussian", control.predictor = list(A = A))
write_golden("spde_result_pcmatern", inputs = c(inputs, list(prior_range = c(0.5, 0.5), prior_sigma = c(1, 0.5))),
             output = c(trim(golden_extract(r2)), list(spde_result = spde_outputs(r2, spde))),
             description = "inla.spde2.result of an inla.spde2.pcmatern field (Gaussian data)")

## One dimension.
knots <- seq(0, 10, by = 0.5)
mesh1 <- fm_mesh_1d(knots)
x <- round(runif(80, 0, 10), 3)
y1 <- round(sin(x) + rnorm(80, sd = 0.3), 4)
A1 <- fm_basis(mesh1, x)
## An explicit prior mean: R-INLA's default for 1-D meshes has a bug (4 pi for
## (4 pi)^(d/2)), which the package corrects.
spde1 <- inla.spde2.matern(mesh1, alpha = 2, theta.prior.mean = c(0, 0))
r3 <- golden_inla(y ~ 1 + f(field, model = spde1), data = list(y = y1, field = seq_len(mesh1$n)),
                  family = "gaussian", control.predictor = list(A = A1))
write_golden("spde_result_1d", inputs = list(knots = knots, x = x, y = y1),
             output = c(trim(golden_extract(r3)), list(spde_result = spde_outputs(r3, spde1))),
             description = "inla.spde2.result of an inla.spde2.matern field on a 1-D mesh (Gaussian data)")
