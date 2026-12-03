## inla.stack and control.predictor = list(A = ...) (M19): the classic SPDE
## workflow with an estimation stack and a prediction stack.
##   spde_stack_objects:  stacks (A, data, tag indices) with and without
##                        compression and removal of unused effects;
##   spde_stack_gaussian: Gaussian fit of the joined stack (intercept and
##                        covariate as effects, pcmatern field, predictions);
##   spde_stack_offset:   the estimation stack alone (unused nodes removed),
##                        with an offset on the observation predictor.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261125)

boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.25, 0.5), offset = c(0.1, 0.3))
field <- function(s) sin(3 * s[, 1]) * cos(2 * s[, 2])

n <- 40
obs <- matrix(round(runif(2 * n), 3), n, 2)
covar <- round(rnorm(n), 1)              # one decimal: repeated values are merged by compression
y <- round(1 + 0.5 * covar + field(obs) + rnorm(n, sd = 0.2), 4)
pred <- matrix(round(runif(2 * 6, 0.1, 0.9), 3), 6, 2)
off <- round(runif(n, -0.5, 0.5), 2)

A.obs <- fm_basis(mesh, obs)
A.pred <- fm_basis(mesh, pred)
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
idx <- inla.spde.make.index("spatial", spde$n.spde)

est <- function(...) inla.stack(data = list(y = y), A = list(A.obs, 1),
                                effects = list(c(list(Intercept = 1), idx), list(covar = covar)),
                                tag = "est", ...)
pred.stack <- function(...) inla.stack(data = list(y = NA), A = list(A.pred),
                                       effects = list(c(list(Intercept = 1), idx)), tag = "pred", ...)
stk.est <- est()
stk.pred <- pred.stack()
stk <- inla.stack(stk.est, stk.pred)

golden_stack <- function(s) {
    tags <- names(s$data$index)
    list(A = golden_sparse(inla.stack.A(s)),
         data = lapply(inla.stack.data(s), golden_vec),
         tags = tags,
         index = lapply(setNames(tags, tags), function(t) lapply(inla.stack.index(s, t), golden_vec)))
}

variants <- list(
    est = stk.est,
    pred = stk.pred,
    joined = stk,
    est_raw = est(compress = FALSE, remove.unused = FALSE),
    joined_raw = inla.stack(est(compress = FALSE, remove.unused = FALSE),
                            pred.stack(compress = FALSE, remove.unused = FALSE),
                            compress = FALSE, remove.unused = FALSE),
    joined_unused = inla.stack(est(compress = FALSE, remove.unused = FALSE),
                               pred.stack(compress = FALSE, remove.unused = FALSE),
                               compress = FALSE, remove.unused = TRUE),
    joined_compress_only = inla.stack(est(compress = FALSE, remove.unused = FALSE),
                                      pred.stack(compress = FALSE, remove.unused = FALSE),
                                      compress = TRUE, remove.unused = FALSE))

inputs <- list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
               obs = golden_matrix(obs), pred = golden_matrix(pred), covar = covar, y = y,
               offset = off, prior_range = c(0.5, 0.5), prior_sigma = c(1, 0.5))
write_golden("spde_stack_objects", inputs = inputs,
             output = list(A_obs = golden_sparse(A.obs), A_pred = golden_sparse(A.pred),
                           stacks = lapply(variants, golden_stack)),
             description = "inla.stack objects: A, data and tag indices, with and without compression")

## Keep the configurations' design matrices (A, pA) and the matrices of the
## first configuration only.
trim <- function(out) {
    out$marginals_random <- NULL
    out$marginals_fixed <- NULL
    cf <- out$configs
    cf$config <- lapply(seq_along(cf$config), function(k) {
        c <- cf$config[[k]]
        c$Predictor <- NULL
        c$APredictor <- NULL
        c$Qinv <- NULL
        if (k > 1) c$Q <- c$Qprior <- c$ll_info <- NULL
        c
    })
    out$configs <- cf
    out
}

formula <- y ~ -1 + Intercept + covar + f(spatial, model = spde)
r1 <- golden_inla(formula, data = inla.stack.data(stk, spde = spde), family = "gaussian",
                  control.predictor = list(A = inla.stack.A(stk), compute = TRUE))
write_golden("spde_stack_gaussian", inputs = inputs, output = trim(golden_extract(r1)),
             description = "Gaussian data through the joined estimation and prediction stacks")

r2 <- golden_inla(formula, data = inla.stack.data(stk.est, spde = spde), family = "gaussian", offset = off,
                  control.predictor = list(A = inla.stack.A(stk.est), compute = TRUE))
write_golden("spde_stack_offset", inputs = inputs, output = trim(golden_extract(r2)),
             description = "Gaussian data through the estimation stack alone, with an offset on eta*")
