## R-INLA's constr = TRUE for SPDE models (integrate-to-zero constraint, with
## f()'s 1e-4 diagonal and the constrained numerical normalising constant):
## the data and mesh of spde_gaussian (spde_models.R, same seed).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261201)

boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.25, 0.5), offset = c(0.1, 0.3))
field <- function(s) sin(3 * s[, 1]) * cos(2 * s[, 2])
n <- 40
obs <- matrix(round(runif(2 * n), 3), n, 2)
pred <- matrix(round(runif(2 * 5, 0.1, 0.9), 3), 5, 2)
s <- rbind(obs, pred)
y <- c(round(1 + field(obs) + rnorm(n, sd = 0.2), 4), rep(NA, nrow(pred)))
A <- fm_basis(mesh, s)
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5), constr = TRUE)
r <- golden_inla(y ~ 1 + f(field, model = spde), data = list(y = y, field = seq_len(mesh$n)),
                 family = "gaussian", control.predictor = list(A = A, compute = TRUE),
                 control.compute = list(config = FALSE))
out <- golden_extract(r)
out$marginals_random <- NULL
write_golden("spde_constr",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                           data = list(sx = s[, 1], sy = s[, 2], y = y)),
             output = out,
             description = "spde_gaussian with constr = TRUE (integrate-to-zero) in inla.spde2.pcmatern")
