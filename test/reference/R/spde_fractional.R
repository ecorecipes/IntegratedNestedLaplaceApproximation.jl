## Fractional SPDE operators (inla.spde2.matern and inla.spde2.pcmatern with
## non-integer alpha, R-INLA's "parsimonious" and "null" approximations):
##   spde_fractional_objects:  the spde2 matrices (M0, M1, M2, B0, B1, B2) and
##                             priors for alpha = 1.5 (2-D, both methods,
##                             matern and pcmatern) and alpha = 0.8 (1-D);
##   spde_fractional_gaussian: Gaussian data, pcmatern field with alpha = 1.5.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))

boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.25, 0.5), offset = c(0.1, 0.3))
mesh1 <- fm_mesh_1d(seq(0, 10, by = 0.5))

spde_object <- function(s) {
    p <- s$param.inla
    list(M0 = golden_sparse(p$M0), M1 = golden_sparse(p$M1), M2 = golden_sparse(p$M2),
         B0 = golden_matrix(p$B0), B1 = golden_matrix(p$B1), B2 = golden_matrix(p$B2),
         theta_mu = golden_vec(p$theta.mu), theta_Q = golden_matrix(p$theta.Q))
}

write_golden("spde_fractional_objects",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                           knots = golden_vec(mesh1$loc)),
             output = list(
                 matern15 = spde_object(inla.spde2.matern(mesh, alpha = 1.5)),
                 matern15_null = spde_object(inla.spde2.matern(mesh, alpha = 1.5, fractional.method = "null")),
                 pcmatern15 = spde_object(inla.spde2.pcmatern(mesh, alpha = 1.5, prior.range = c(0.5, 0.5),
                                                              prior.sigma = c(1, 0.5))),
                 matern08_1d = spde_object(inla.spde2.matern(mesh1, alpha = 0.8)),
                 matern08_1d_null = spde_object(inla.spde2.matern(mesh1, alpha = 0.8, fractional.method = "null"))),
             description = "spde2 matrices and priors of fractional Matern models (alpha 1.5 on a 2-D mesh, 0.8 on a 1-D mesh)")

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

set.seed(20270401)
field <- function(s) sin(3 * s[, 1]) * cos(2 * s[, 2])
n <- 50
obs <- matrix(round(runif(2 * n), 3), n, 2)
y <- round(1 + field(obs) + rnorm(n, sd = 0.2), 4)
A <- fm_basis(mesh, obs)
spde <- inla.spde2.pcmatern(mesh, alpha = 1.5, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
r <- golden_inla(y ~ 1 + f(field, model = spde), data = list(y = y, field = seq_len(mesh$n)),
                 family = "gaussian", control.predictor = list(A = A, compute = TRUE))
write_golden("spde_fractional_gaussian",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                           data = list(sx = obs[, 1], sy = obs[, 2], y = y), alpha = 1.5,
                           prior_range = c(0.5, 0.5), prior_sigma = c(1, 0.5), A = golden_sparse(A)),
             output = trim_configs(golden_extract(r)),
             description = "Gaussian data, pcmatern field with alpha = 1.5 (parsimonious fractional approximation)")
