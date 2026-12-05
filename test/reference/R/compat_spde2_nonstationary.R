## A non-stationary Matérn field on a 1-D mesh, with six θ (three B-spline
## coefficients each for the log standard deviation and the log range, as in
## the Gaussian-process vignette): Gaussian data of a function whose
## smoothness varies, through the mesh's projector. R-INLA computes the
## field's parameters at the nodes with ArmPL's dgemv('T') of seven rows,
## whose arithmetic depends on the number of columns (the row's neighbours).
##
## Usage (from the package root):
##   Rscript test/reference/R/compat_spde2_nonstationary.R
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261205)

n <- 100
x <- sort(round(runif(n), 4))
y <- round(sin(2 * pi * x^3)^3 + rnorm(n, sd = 0.2), 4)
mesh <- fm_mesh_1d(seq(0, 1, by = 1 / 64))
A <- fm_basis(mesh, x)
splines <- as.matrix(fm_raw_basis(mesh, type = "b.spline", n = 3, degree = 2))
B <- inla.spde2.matern.sd.basis(mesh, B.sd = cbind(log(sd(y)), splines), B.range = cbind(log(0.25), splines))
spde <- inla.spde2.matern(mesh, alpha = 2, B.tau = B$B.tau, B.kappa = B$B.kappa, theta.prior.mean = rep(0, 6),
                          theta.prior.prec = 1)
r <- golden_inla(y ~ -1 + f(field, model = spde), data = list(y = y, field = seq_len(mesh$m)),
                 family = "gaussian", control.predictor = list(A = A, compute = TRUE),
                 control.compute = list(dic = TRUE, waic = TRUE))
out <- golden_extract(r)
out$marginals_random <- NULL
out$configs$config <- lapply(seq_along(out$configs$config), function(k) {
    c <- out$configs$config[[k]]
    c$Predictor <- c$APredictor <- c$Qinv <- NULL
    if (k > 2) c$Q <- c$Qprior <- c$ll_info <- NULL
    c
})
write_golden("compat_spde2_nonstationary",
             inputs = list(knots = mesh$loc, data = list(x = x, y = y), A = golden_sparse(A),
                           B_tau = golden_matrix(B$B.tau), B_kappa = golden_matrix(B$B.kappa)),
             output = out,
             description = "Gaussian data, a non-stationary spde2.matern field (six theta) on a 1-D mesh via a projector")
