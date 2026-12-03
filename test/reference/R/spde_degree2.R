## Degree-2 1-D meshes (M19): fm_mesh_1d(degree = 2) with each boundary
## condition, its quadratic B-spline basis and finite element matrices, and
## an SPDE model on it.
##   spde_mesh1d_degree2:   meshes, fm_fem (c0, c1, g1, g2, g01, g02, g12),
##                          fm_basis with derivatives, spde2 objects;
##   spde_degree2_gaussian: Gaussian data, pcmatern field on a degree-2 mesh.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261128)

loc1 <- c(0, 0.4, 1.1, 1.5, 2.6, 3)
pts1 <- c(-0.5, 0, 0.25, 0.4, 0.9, 1.5, 2.2, 3, 3.4)
golden_fem <- function(fem) {
    lapply(fem[intersect(c("c0", "c1", "g1", "g2", "g01", "g02", "g12", "cc"), names(fem))], golden_sparse)
}
specs <- list(list(boundary = c("neumann", "neumann"), free.clamped = FALSE),
              list(boundary = c("dirichlet", "free"), free.clamped = FALSE),
              list(boundary = c("free", "dirichlet"), free.clamped = FALSE),
              list(boundary = c("free", "free"), free.clamped = TRUE),
              list(boundary = c("cyclic", "cyclic"), free.clamped = FALSE))
meshes <- lapply(specs, function(s) {
    m <- if (s$boundary[1] == "cyclic") fm_mesh_1d(loc1, interval = c(0, 3.5), boundary = s$boundary, degree = 2)
         else fm_mesh_1d(loc1, boundary = s$boundary, degree = 2, free.clamped = s$free.clamped)
    b <- fm_basis(m, pts1, derivatives = TRUE)
    list(boundary = s$boundary, free_clamped = s$free.clamped, interval = m$interval, loc = m$loc, m = m$m,
         mid = m$mid, fem = golden_fem(fm_fem(m, order = 2)),
         A = golden_sparse(b$A), dA = golden_sparse(b$dA), d2A = golden_sparse(b$d2A))
})

## SPDE objects and a fit on a finer degree-2 mesh.
knots <- seq(0, 10, by = 0.5)
mesh <- fm_mesh_1d(knots, degree = 2)
pc <- inla.spde2.pcmatern(mesh, prior.range = c(2, 0.5), prior.sigma = c(1, 0.5))
mat <- inla.spde2.matern(mesh, constr = TRUE)
spde_object <- function(s) {
    list(B0 = golden_matrix(s$param.inla$B0), B1 = golden_matrix(s$param.inla$B1),
         B2 = golden_matrix(s$param.inla$B2), theta_mu = golden_vec(s$param.inla$theta.mu),
         M0 = golden_sparse(s$param.inla$M0), M1 = golden_sparse(s$param.inla$M1),
         M2 = golden_sparse(s$param.inla$M2),
         constr_A = if (!is.null(s$f$extraconstr)) golden_matrix(s$f$extraconstr$A))
}
write_golden("spde_mesh1d_degree2",
             inputs = list(loc1 = loc1, points1 = pts1, knots = knots),
             output = list(mesh1d = meshes, pcmatern = spde_object(pc), matern = spde_object(mat),
                           fine_mid = mesh$mid, fine_m = mesh$m),
             description = "fm_mesh_1d(degree = 2): basis with derivatives, fm_fem and spde2 objects")

n <- 50
x <- round(runif(n, 0, 10), 3)
xp <- round(seq(0.5, 9.5, length.out = 4), 3)
y <- c(round(1 + sin(x) + rnorm(n, sd = 0.3), 4), rep(NA, length(xp)))
s <- c(x, xp)
A <- fm_basis(mesh, s)
r <- golden_inla(y ~ 1 + f(field, model = pc), data = list(y = y, field = seq_len(mesh$m)),
                 family = "gaussian", control.predictor = list(A = A, compute = TRUE))
out <- golden_extract(r)
out$marginals_random <- NULL
out$configs$config <- lapply(seq_along(out$configs$config), function(k) {
    c <- out$configs$config[[k]]
    c$Predictor <- NULL
    c$APredictor <- NULL
    c$Qinv <- NULL
    if (k > 2) c$Q <- c$Qprior <- c$ll_info <- NULL
    c
})
write_golden("spde_degree2_gaussian",
             inputs = list(knots = knots, x = s, y = y, A = golden_sparse(A)),
             output = out,
             description = "Gaussian data, pcmatern field on fm_mesh_1d(seq(0, 10, by = 0.5), degree = 2)")
