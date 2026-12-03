## SPDE models end to end (M11): a Matérn field on an fmesher mesh observed at
## scattered locations through a projector matrix, with prediction locations
## (missing responses).
##   spde_gaussian: Gaussian data, inla.spde2.pcmatern;
##   spde_poisson:  Poisson counts with exposures, inla.spde2.pcmatern;
##   spde_matern:   Gaussian data, inla.spde2.matern (default mvnorm prior).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261201)

boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.25, 0.5), offset = c(0.1, 0.3))
field <- function(s) sin(3 * s[, 1]) * cos(2 * s[, 2])

## Keep the per-configuration matrices of the first `keep` configurations only.
trim_configs <- function(out, keep = 2) {
    out$marginals_random <- NULL
    cf <- out$configs
    cf$config <- lapply(seq_along(cf$config), function(k) {
        c <- cf$config[[k]]
        c$Predictor <- NULL
        c$APredictor <- NULL
        c$Qinv <- NULL
        if (k > keep) c$Q <- c$Qprior <- c$ll_info <- NULL
        c
    })
    out$configs <- cf
    out
}

mesh_inputs <- list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv))

## Gaussian data, pcmatern.
n <- 40
obs <- matrix(round(runif(2 * n), 3), n, 2)
pred <- matrix(round(runif(2 * 5, 0.1, 0.9), 3), 5, 2)
s <- rbind(obs, pred)
y <- c(round(1 + field(obs) + rnorm(n, sd = 0.2), 4), rep(NA, nrow(pred)))
A <- fm_basis(mesh, s)
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
r1 <- golden_inla(y ~ 1 + f(field, model = spde), data = list(y = y, field = seq_len(mesh$n)),
                  family = "gaussian", control.predictor = list(A = A, compute = TRUE))
write_golden("spde_gaussian",
             inputs = c(mesh_inputs, list(data = list(sx = s[, 1], sy = s[, 2], y = y),
                                          prior_range = c(0.5, 0.5), prior_sigma = c(1, 0.5),
                                          A = golden_sparse(A))),
             output = trim_configs(golden_extract(r1)),
             description = "Gaussian data, pcmatern field via a projector matrix, 5 prediction locations")

## Poisson counts with exposures, pcmatern.
m <- 50
obs <- matrix(round(runif(2 * m), 3), m, 2)
pred <- matrix(round(runif(2 * 3, 0.1, 0.9), 3), 3, 2)
s <- rbind(obs, pred)
E <- round(runif(m + nrow(pred), 0.5, 2), 2)
y <- c(rpois(m, E[1:m] * exp(0.5 + field(obs))), rep(NA, nrow(pred)))
A <- fm_basis(mesh, s)
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
r2 <- golden_inla(y ~ 1 + f(field, model = spde), data = list(y = y, field = seq_len(mesh$n)),
                  family = "poisson", E = E,
                  control.predictor = list(A = A, compute = TRUE))
write_golden("spde_poisson",
             inputs = c(mesh_inputs, list(data = list(sx = s[, 1], sy = s[, 2], y = y, E = E),
                                          prior_range = c(0.5, 0.5), prior_sigma = c(1, 0.5),
                                          A = golden_sparse(A))),
             output = trim_configs(golden_extract(r2)),
             description = "Poisson counts with exposures, pcmatern field via a projector matrix")

## Gaussian data, spde2.matern with its default prior (no prediction rows).
k <- 60
obs <- matrix(round(runif(2 * k), 3), k, 2)
y <- round(2 + field(obs) + rnorm(k, sd = 0.3), 4)
A <- fm_basis(mesh, obs)
spde <- inla.spde2.matern(mesh)
r3 <- golden_inla(y ~ 1 + f(field, model = spde), data = list(y = y, field = seq_len(mesh$n)),
                  family = "gaussian", control.predictor = list(A = A, compute = TRUE))
write_golden("spde_matern",
             inputs = c(mesh_inputs, list(data = list(sx = obs[, 1], sy = obs[, 2], y = y),
                                          A = golden_sparse(A))),
             output = trim_configs(golden_extract(r3)),
             description = "Gaussian data, spde2.matern field (default prior) via a projector matrix")
