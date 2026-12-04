## The excursions package (2.5.11) on published examples, for the package's
## excursion sets, contour maps and Gaussian integrals (test/excursions):
## * the Gaussian example of Bolin and Lindgren (2018, Journal of Statistical
##   Software 86(5), Section 3, and the package's vignette): a Matérn SPDE
##   field on a 20 x 20 lattice mesh observed at 100 random locations under
##   Gaussian noise of known variance, whose Gaussian posterior (mean and
##   sparse precision) excursions() (also with the quantile correction),
##   contourmap() and gaussint() analyse;
## * the example of excursions.inla's documentation: an AR(1) process with a
##   covariate, observed at 50 of its 100 times, fitted by R-INLA with a
##   stack of observations and predictions, its "pred" rows analysed by every
##   method (EB, QC, NI, NIQC, iNIQC) and their contour maps (EB, QC);
## * a Poisson model with an intrinsic random walk, whose sum-to-zero
##   constraint excursions.inla leaves out.
## The data are simulated here and stored with the results. excursions is
## run with fixed seeds and F.limit = 1 (the whole excursion functions).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(excursions))

n_iter <- 100000L

## --- The JSS example: a Gaussian posterior.
set.seed(20261204)
x <- seq(from = 0, to = 10, length.out = 20)
mesh <- fmesher::fm_rcdt_2d_inla(lattice = fmesher::fm_lattice_2d(x = x, y = x), extend = FALSE, refine = FALSE)
spde <- inla.spde2.matern(mesh, alpha = 2)
obs.loc <- 10 * cbind(runif(100), runif(100))
Q <- inla.spde2.precision(spde, theta = c(log(sqrt(0.5)), 0))
field <- as.vector(solve(chol(Q), rnorm(nrow(Q))))
A <- fmesher::fm_basis(mesh, loc = obs.loc)
sigma2.e <- 0.01
Y <- as.vector(A %*% field + rnorm(100) * sqrt(sigma2.e))
Q.post <- Q + (t(A) %*% A) / sigma2.e
mu.post <- as.vector(solve(Q.post, (t(A) %*% Y) / sigma2.e))

exc <- function(type) {
    r <- excursions(mu = mu.post, Q = Q.post, alpha = 0.1, type = type, u = 0, F.limit = 1, n.iter = n_iter,
                    seed = 1, max.threads = 1)
    list(F = golden_vec(r$F), F_error = golden_vec(r$meta$Fe), E = golden_vec(r$E), M = golden_vec(r$M),
         G = golden_vec(r$G), rho = golden_vec(r$rho), vars = golden_vec(r$vars))
}
excursion_sets <- list(above = exc(">"), below = exc("<"), avoiding = exc("!="), contour = exc("="))
## The quantile correction, for marginals with heavier tails than the Gaussian's.
rho.qc <- pnorm(mu.post / sqrt(1.5 * excursion_sets$above$vars))
r.qc <- excursions(mu = mu.post, Q = Q.post, alpha = 0.1, type = ">", u = 0, F.limit = 1, n.iter = n_iter, seed = 1,
                   max.threads = 1, method = "QC", rho = rho.qc)
excursion_sets$qc <- list(F = golden_vec(r.qc$F), F_error = golden_vec(r.qc$meta$Fe), E = golden_vec(r.qc$E))

cm <- contourmap(mu = mu.post, Q = Q.post, n.levels = 4, alpha = 0.1, F.limit = 1, n.iter = n_iter, seed = 1,
                 compute = list(F = TRUE, measures = c("P0", "P1", "P2", "P0-bound", "P1-bound", "P2-bound")),
                 max.threads = 1)
contour_map <- list(u = golden_vec(cm$u), u_e = golden_vec(cm$u.e), G = golden_vec(cm$G), map = golden_vec(cm$map),
                    F = golden_vec(cm$F), M = golden_vec(cm$M), rho = golden_vec(cm$rho), P0 = cm$P0, P1 = cm$P1,
                    P1_error = cm$P1.error, P2 = cm$P2, P2_error = cm$P2.error, P0_bound = cm$P0.bound,
                    P1_bound = cm$P1.bound, P2_bound = cm$P2.bound)
## The P2 measures of the maps with 1 to 4 levels, the papers' way to choose a map.
P2 <- lapply(1:4, function(k) {
    m <- contourmap(mu = mu.post, Q = Q.post, n.levels = k, n.iter = n_iter, seed = 1,
                    compute = list(F = FALSE, measures = "P2"), max.threads = 1)
    list(P2 = m$P2, P2_error = m$P2.error)
})

gi <- gaussint(mu = mu.post, Q = Q.post, a = mu.post - 1, b = mu.post + 1, n.iter = n_iter, seed = 1,
               max.threads = 1)

## --- excursions.inla's example: an AR(1) process with a covariate.
set.seed(20261205)
rho <- 0.9
tau <- 15
tau.e <- 1
n <- 100
t <- 1:n
mu <- 10 * ((t < n / 2) * (t - n / 2) + (t >= n / 2) * (n / 2 - t) + n / 4) / n
Q.ar <- tau * Matrix::sparseMatrix(i = c(1:n, 2:n), j = c(1:n, 1:(n - 1)),
                                   x = c(1, rep(1 + rho^2, n - 2), 1, rep(-rho, n - 1)), dims = c(n, n),
                                   symmetric = TRUE)
X <- mu + as.vector(solve(chol(Q.ar), rnorm(n)))
n.obs <- 50
obs.loc <- sample(1:n, n.obs)
A.obs <- Matrix::sparseMatrix(i = 1:n.obs, j = obs.loc, x = rep(1, n.obs), dims = c(n.obs, n))
Y.obs <- as.vector(A.obs %*% X + rnorm(n.obs) / sqrt(tau.e))
ef <- list(c(list(ar = t), list(cov = mu)))
s.obs <- inla.stack(data = list(y = Y.obs), A = list(A.obs), effects = ef, tag = "obs")
s.pre <- inla.stack(data = list(y = NA), A = list(1), effects = ef, tag = "pred")
stack <- inla.stack(s.obs, s.pre)
r <- golden_inla(y ~ -1 + cov + f(ar, model = "ar1"), family = "normal", data = inla.stack.data(stack),
                 control.predictor = list(A = inla.stack.A(stack), compute = TRUE),
                 control.compute = list(return.marginals.predictor = TRUE))
pred <- inla.stack.index(stack, "pred")$data
## The results cover the tag's rows, in their order.
methods <- list()
for (m in c("EB", "QC", "NI", "NIQC", "iNIQC")) {
    e <- excursions.inla(r, stack = stack, tag = "pred", u = 0, type = ">", method = m, alpha = 0.1, F.limit = 1,
                         n.iter = n_iter, seed = 1, max.threads = 1)
    methods[[m]] <- list(F = golden_vec(e$F), E = golden_vec(e$E), rho = golden_vec(e$rho), mean = golden_vec(e$mean),
                         vars = golden_vec(e$vars))
}
maps <- list()
for (m in c("EB", "QC")) {
    cm <- contourmap.inla(r, stack = stack, tag = "pred", method = m, n.levels = 2, alpha = 0.1, F.limit = 1,
                          n.iter = n_iter, seed = 1, compute = list(F = TRUE, measures = c("P0", "P1", "P2")),
                          max.threads = 1)
    maps[[m]] <- list(u = golden_vec(cm$u), G = golden_vec(cm$G), F = golden_vec(cm$F), M = golden_vec(cm$M),
                      rho = golden_vec(cm$rho), P0 = cm$P0, P1 = cm$P1, P1_error = cm$P1.error, P2 = cm$P2,
                      P2_error = cm$P2.error)
}

## --- A constrained term: a Poisson model with an intrinsic random walk (a
## sum-to-zero constraint). excursions.inla integrates the configurations'
## precisions without the constraint.
set.seed(3)
y.rw <- rpois(30, exp(1 + sin((1:30) / 5)))
r.rw <- golden_inla(y ~ 1 + f(t, model = "rw1", scale.model = TRUE), family = "poisson",
                    data = data.frame(y = y.rw, t = 1:30))
e.rw <- excursions.inla(r.rw, name = "t", u = 0, type = ">", method = "EB", alpha = 1, F.limit = 1, n.iter = n_iter,
                        seed = 1, max.threads = 1)

write_golden("excursions",
             inputs = list(n_iter = n_iter,
                           jss = list(mu_post = golden_vec(mu.post), Q_post = golden_sparse(Q.post),
                                      rho_qc = golden_vec(rho.qc)),
                           ar1 = list(y_obs = Y.obs, obs_loc = obs.loc, mu = mu, n = n),
                           rw1 = list(y = y.rw)),
             output = list(jss = list(excursions = excursion_sets, contourmap = contour_map, P2_levels = P2,
                                      gaussint = list(P = gi$P, E = gi$E)),
                           ar1 = list(methods = methods, contourmaps = maps, pred_rows = pred,
                                      summary_hyperpar = golden_df(r$summary.hyperpar),
                                      summary_fixed = golden_df(r$summary.fixed)),
                           rw1 = list(F = golden_vec(e.rw$F), rho = golden_vec(e.rw$rho), theta = golden_vec(r.rw$mode$theta))),
             description = "excursions 2.5.11: the JSS paper's Gaussian SPDE example (excursions, contourmap, gaussint) and excursions.inla's AR(1) example (EB, QC, NI, NIQC, iNIQC; contourmap.inla EB and QC); excursions.inla on a constrained rw1")
