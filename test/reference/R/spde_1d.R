## A Matérn field on a 1-D mesh (M11): Gaussian data at scattered positions
## through the mesh's projector, pcmatern prior, and prediction positions.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261202)

mesh <- fm_mesh_1d(seq(0, 10, by = 0.5))
n <- 30
x <- c(round(runif(n, 0, 10), 3), c(2.25, 5.5, 8.125))
y <- c(round(sin(x[1:n]) + rnorm(n, sd = 0.3), 4), rep(NA, 3))
A <- fm_basis(mesh, x)
spde <- inla.spde2.pcmatern(mesh, prior.range = c(2, 0.5), prior.sigma = c(1, 0.5))
r <- golden_inla(y ~ 1 + f(field, model = spde), data = list(y = y, field = seq_len(mesh$m)),
                 family = "gaussian", control.predictor = list(A = A, compute = TRUE))
out <- golden_extract(r)
out$marginals_random <- NULL
out$configs$config <- lapply(seq_along(out$configs$config), function(k) {
    c <- out$configs$config[[k]]
    c$Predictor <- c$APredictor <- c$Qinv <- NULL
    if (k > 2) c$Q <- c$Qprior <- c$ll_info <- NULL
    c
})
write_golden("spde_1d",
             inputs = list(knots = mesh$loc, data = list(x = x, y = y),
                           prior_range = c(2, 0.5), prior_sigma = c(1, 0.5), A = golden_sparse(A)),
             output = out,
             description = "Gaussian data, pcmatern field on a 1-D mesh via a projector matrix, 3 predictions")
