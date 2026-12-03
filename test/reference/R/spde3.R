## spde3 and non-diagonal theta priors (M19).
##   spde3_gaussian:          R-INLA's (internal, experimental) spde3 model,
##                            Q = D0 (D1 M0 D1 + D2 D1 M1 + M1' D1 D2 + M2 + M3' D3 M3) D0,
##                            built with INLA:::inla.spde3.generic: a Matérn
##                            field plus a penalty on its differences along x
##                            (M3 = A_shift - I) with weight exp(theta3), and a
##                            joint (non-diagonal) mvnorm prior;
##   spde2_matern_prec_matrix: inla.spde2.matern with a non-diagonal
##                            theta.prior.prec (a joint mvnorm prior).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261129)

boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.25, 0.5), offset = c(0.1, 0.3))
fem <- fm_fem(mesh, order = 2)
field <- function(s) sin(3 * s[, 1]) * cos(2 * s[, 2])

k <- 60
obs <- matrix(round(runif(2 * k), 3), k, 2)
y <- round(2 + field(obs) + rnorm(k, sd = 0.3), 4)
A <- fm_basis(mesh, obs)
shifted <- mesh$loc[, 1:2] + matrix(c(0.05, 0), mesh$n, 2, byrow = TRUE)
M3 <- fm_basis(mesh, shifted) - Matrix::Diagonal(mesh$n)

trim <- function(out) {
    out$marginals_random <- NULL
    out$configs$config <- lapply(seq_along(out$configs$config), function(j) {
        c <- out$configs$config[[j]]
        c$Predictor <- NULL
        c$APredictor <- NULL
        c$Qinv <- NULL
        if (j > 2) c$Q <- c$Qprior <- c$ll_info <- NULL
        c
    })
    out
}
inputs <- list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
               data = list(sx = obs[, 1], sy = obs[, 2], y = y), A = golden_sparse(A),
               shifted = golden_matrix(shifted))

theta.mu <- c(0, log(sqrt(8) / 0.5), 0)
theta.Q <- matrix(c(0.5, 0.1, 0, 0.1, 0.5, 0.1, 0, 0.1, 1), 3, 3)
spde3 <- suppressWarnings(INLA:::inla.spde3.generic(
    M0 = fem$c0, M1 = fem$g1, M2 = fem$g2, M3 = M3,
    B0 = matrix(c(0, 1, 0, 0), 1, 4), B1 = matrix(c(0, 0, 2, 0), 1, 4), B2 = 1,
    B3 = matrix(c(0, 0, 0, 1), 1, 4), theta.mu = theta.mu, theta.Q = theta.Q, transform = "identity"))
r1 <- golden_inla(y ~ 1 + f(field, model = spde3), data = list(y = y, field = seq_len(mesh$n)),
                  family = "gaussian", control.predictor = list(A = A, compute = TRUE))
write_golden("spde3_gaussian",
             inputs = c(inputs, list(M3 = golden_sparse(M3), theta_mu = theta.mu, theta_Q = golden_matrix(theta.Q))),
             output = trim(golden_extract(r1)),
             description = "spde3: Matern field plus an x-difference penalty (M3), joint mvnorm prior")

Q <- matrix(c(0.2, 0.1, 0.1, 0.5), 2, 2)
spde <- inla.spde2.matern(mesh, theta.prior.prec = Q)
r2 <- golden_inla(y ~ 1 + f(field, model = spde), data = list(y = y, field = seq_len(mesh$n)),
                  family = "gaussian", control.predictor = list(A = A, compute = TRUE))
write_golden("spde2_matern_prec_matrix",
             inputs = c(inputs, list(theta_prior_prec = golden_matrix(Q),
                                     theta_mu = golden_vec(spde$param.inla$theta.mu),
                                     hyper = spde$f$hyper.default$theta1$param)),
             output = trim(golden_extract(r2)),
             description = "spde2.matern with a non-diagonal theta.prior.prec (joint mvnorm prior)")
