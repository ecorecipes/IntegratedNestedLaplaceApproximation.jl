## Linear combinations of the linear predictor (inla.make.lincomb with
## "Predictor" and "APredictor" entries), which R-INLA expands into the latent
## nodes through the rows of A (Predictor) and pA·A (APredictor), summing
## repeated nodes in its order (inla.c), with their correlation matrix:
##   compat_lincomb_predictor: poisson_iid_rw1's model (Predictor rows only),
##     one combination mixing Predictor rows and the intercept;
##   compat_lincomb_apredictor: spde_gaussian's model as R fits it, the
##     response through control.predictor's A (APredictor and Predictor rows).
source(file.path("test", "reference", "R", "golden_io.R"))
na_except <- function(n, at, w) { v <- rep(NA, n); v[at] <- w; v }

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "poisson_iid_rw1.json"))
d <- as.data.frame(g$inputs$data)
n <- nrow(d)
lc1 <- inla.make.lincomb(Predictor = na_except(n, 1:2, c(1, -1)))
lc2 <- inla.make.lincomb(Predictor = na_except(n, 3:4, c(0.5, 0.5)), "(Intercept)" = 1)
lc3 <- inla.make.lincomb(Predictor = rep(1 / n, n))
names(lc1) <- "lc1"; names(lc2) <- "lc2"; names(lc3) <- "lc3"
r <- golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"), family = "poisson", E = E, data = d,
                 lincomb = c(lc1, lc2, lc3), control.inla = list(lincomb.derived.correlation.matrix = TRUE))
out <- golden_extract(r)
out$lincomb_covariance <- golden_matrix(r$misc$lincomb.derived.covariance.matrix)
write_golden("compat_lincomb_predictor",
             inputs = list(data = as.list(d)),
             output = out,
             description = "Linear combinations of Predictor rows (and the intercept), Poisson iid + rw1")

## spde_gaussian's mesh (spde_models.R), its projector and response.
g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "spde_gaussian.json"))
boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fmesher::fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.25, 0.5), offset = c(0.1, 0.3))
stopifnot(mesh$n == g$inputs$A$ncol)
A <- Matrix::sparseMatrix(i = g$inputs$A$i, j = g$inputs$A$j, x = as.numeric(g$inputs$A$x),
                          dims = c(g$inputs$A$nrow, g$inputs$A$ncol))
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
y <- suppressWarnings(as.numeric(g$inputs$data$y))
m <- nrow(A)
k <- ncol(A)
lca <- inla.make.lincomb(APredictor = na_except(m, 1, 1))
lcb <- inla.make.lincomb(APredictor = na_except(m, c(2, 5), c(1, -1)), Predictor = na_except(k, 3, 2))
lcc <- inla.make.lincomb(Predictor = rep(1 / k, k), "(Intercept)" = -1)
names(lca) <- "lca"; names(lcb) <- "lcb"; names(lcc) <- "lcc"
r <- golden_inla(y ~ 1 + f(field, model = spde), data = list(y = y, field = seq_len(k)), family = "gaussian",
                 control.predictor = list(A = A, compute = TRUE), lincomb = c(lca, lcb, lcc),
                 control.inla = list(lincomb.derived.correlation.matrix = TRUE))
out <- golden_extract(r)
out$lincomb_covariance <- golden_matrix(r$misc$lincomb.derived.covariance.matrix)
write_golden("compat_lincomb_apredictor",
             inputs = list(y = y, A = golden_sparse(A)),
             output = out,
             description = "Linear combinations of APredictor and Predictor rows, spde_gaussian's model with control.predictor's A")
