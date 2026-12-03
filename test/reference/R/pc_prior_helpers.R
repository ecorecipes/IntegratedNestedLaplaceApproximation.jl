## R-INLA's helper functions of the PC priors that no model of the inla
## program takes: the von Mises concentration's (inla.pc.[dpq]vm0,
## inla.pc.[dpq]vminf), the multivariate simplex and sphere priors
## (inla.pc.multvar.*) and the correlation matrices' (inla.pc.cormat.*), at
## fixed points, for test/latent/test_pc_prior_functions.jl. (A diagonal H
## given to inla.pc.multvar.sphere.d as a vector or a Diagonal fails in
## R-INLA 26.11.21, so the diagonal case takes the dense matrix.)
##
##   Rscript test/reference/R/pc_prior_helpers.R
source(file.path("test", "reference", "R", "golden_io.R"))

ps <- c(0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)

k <- c(1e-5, 5e-5, 1e-3, 0.05, 0.5, 1, 2, 5, 10, 50, 1000, 2e5)
vm0 <- list(lambda = 1.5, k = k, logd = inla.pc.dvm0(k, lambda = 1.5, log = TRUE), p = inla.pc.pvm0(k, lambda = 1.5),
            q = inla.pc.qvm0(ps, lambda = 1.5), u = 0.5, alpha = 0.1,
            lambda_u = INLA:::inla.pc.vm0.lambda(0.5, 0.1))
k <- c(1e-3, 0.05, 0.5, 1, 2, 5, 10, 50, 1000, 2e5)
vminf <- list(lambda = 2, k = k, logd = inla.pc.dvminf(k, lambda = 2, log = TRUE), p = inla.pc.pvminf(k, lambda = 2),
              q = inla.pc.qvminf(ps, lambda = 2), u = 0.5, alpha = 0.1,
              lambda_u = INLA:::inla.pc.vminf.lambda(0.5, 0.1))

b <- c(0.5, 1, 2)
x <- rbind(c(0.1, 0.2, 0.3), c(1, 0.5, 2), c(0.01, 0.02, 0.5))
linear <- function(x, inverse = FALSE, derivative = FALSE) if (derivative) 1 + 0 * x else x
simplex <- list(lambda = 0.7, b = b, x = golden_matrix(x),
                logd = inla.pc.multvar.simplex.d(x, lambda = 0.7, log = TRUE, b = b),
                logd_linear = inla.pc.multvar.simplex.d(x, lambda = 0.7, log = TRUE, b = b, h = linear))
H <- matrix(c(2, 0.5, 0.1, 0.5, 1, 0.2, 0.1, 0.2, 3), 3, 3)
y <- rbind(c(0.1, -0.2, 0.3), c(1, 0.5, -2), c(0.01, 0.02, 0.05))
sphere <- list(lambda = 1.3, H = golden_matrix(H), x = golden_matrix(y),
               logd = inla.pc.multvar.sphere.d(y, lambda = 1.3, log = TRUE, H = H),
               logd_diagonal = inla.pc.multvar.sphere.d(y, lambda = 1.3, log = TRUE, H = diag(c(2, 1, 3))))
h <- list(x = c(0.1, 2), h = inla.pc.multvar.h.default(c(0.1, 2)),
          inverse = inla.pc.multvar.h.default(c(0.1, 2), inverse = TRUE),
          derivative = inla.pc.multvar.h.default(c(0.1, 2), derivative = TRUE))

theta3 <- c(1, 2, 0.5)
theta4 <- c(0.3, 1.2, 2.5, 1.9, 0.7, 1.4)
R4 <- inla.pc.cormat.theta2R(theta4)
cormat <- list(theta3 = theta3, R3 = golden_matrix(inla.pc.cormat.theta2R(theta3)),
               theta4 = theta4, R4 = golden_matrix(R4), R4_theta = inla.pc.cormat.R2theta(R4),
               r4 = inla.pc.cormat.R2r(R4), r4_theta = inla.pc.cormat.r2theta(inla.pc.cormat.R2r(R4)),
               theta4_r = inla.pc.cormat.theta2r(theta4), dim2p = inla.pc.cormat.dim2p(6),
               p2dim = inla.pc.cormat.p2dim(4), lambda = 1.2,
               logd3 = inla.pc.cormat.dtheta(theta3, lambda = 1.2, log = TRUE),
               logd4 = inla.pc.cormat.dtheta(theta4, lambda = 1.2, log = TRUE))

write_golden("pc_prior_helpers", inputs = list(probabilities = ps),
             output = list(vm0 = vm0, vminf = vminf, simplex = simplex, sphere = sphere, h = h, cormat = cormat),
             description = "R-INLA's von Mises, multivariate and correlation-matrix PC prior helpers")
