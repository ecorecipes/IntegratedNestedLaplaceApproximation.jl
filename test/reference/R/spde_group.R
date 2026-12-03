## Groups, replicates and n.iid.group for SPDE terms (M19): a field observed
## at three times, through inla.stack with inla.spde.make.A/make.index.
##   spde_group_ar1:   f(field, model = spde, group = field.group,
##                       control.group = list(model = "ar1"));
##   spde_replicate:   f(field, model = spde, replicate = field.repl);
##   spde_iid_group:   inla.spde2.pcmatern(..., n.iid.group = 3, constr = TRUE).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261126)

boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.3, 0.6), offset = c(0.1, 0.3))
field <- function(s, t) sin(3 * s[, 1] + t / 2) * cos(2 * s[, 2])

k <- 3
n <- 30
loc <- matrix(round(runif(2 * n * k), 3), n * k, 2)
time <- rep(seq_len(k), each = n)
y <- round(1 + field(loc, time) + rnorm(n * k, sd = 0.2), 4)

trim <- function(out) {
    out$marginals_random <- NULL
    out$marginals_fixed <- NULL
    cf <- out$configs
    cf$config <- lapply(seq_along(cf$config), function(j) {
        c <- cf$config[[j]]
        c$Predictor <- NULL
        c$APredictor <- NULL
        c$Qinv <- NULL
        if (j > 1) c$Q <- c$Qprior <- c$ll_info <- NULL
        c
    })
    out$configs <- cf
    out
}
inputs <- list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
               sx = loc[, 1], sy = loc[, 2], time = time, y = y,
               prior_range = c(0.5, 0.5), prior_sigma = c(1, 0.5))
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))

## Groups with AR(1) dependence.
idx <- inla.spde.make.index("field", spde$n.spde, n.group = k)
A <- inla.spde.make.A(mesh, loc, group = time, n.group = k)
stk <- inla.stack(data = list(y = y), A = list(A), effects = list(c(idx, list(Intercept = 1))), tag = "est")
r1 <- golden_inla(y ~ -1 + Intercept + f(field, model = spde, group = field.group,
                                          control.group = list(model = "ar1")),
                  data = inla.stack.data(stk, spde = spde), family = "gaussian",
                  control.predictor = list(A = inla.stack.A(stk), compute = TRUE))
write_golden("spde_group_ar1", inputs = c(inputs, list(A = golden_sparse(A), stack_A = golden_sparse(inla.stack.A(stk)))),
             output = trim(golden_extract(r1)),
             description = "pcmatern field in three AR(1)-dependent groups, through a stack")

## Independent replicates.
idx <- inla.spde.make.index("field", spde$n.spde, n.repl = k)
A <- inla.spde.make.A(mesh, loc, repl = time, n.repl = k)
stk <- inla.stack(data = list(y = y), A = list(A), effects = list(c(idx, list(Intercept = 1))), tag = "est")
r2 <- golden_inla(y ~ -1 + Intercept + f(field, model = spde, replicate = field.repl),
                  data = inla.stack.data(stk, spde = spde), family = "gaussian",
                  control.predictor = list(A = inla.stack.A(stk), compute = TRUE))
write_golden("spde_replicate", inputs = c(inputs, list(A = golden_sparse(A), stack_A = golden_sparse(inla.stack.A(stk)))),
             output = trim(golden_extract(r2)),
             description = "pcmatern field with three independent replicates, through a stack")

## An explicitly iid-replicated model whose replicates average to zero.
spde3g <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5), n.iid.group = k,
                              constr = TRUE)
idx <- inla.spde.make.index("field", spde3g$n.spde)
A <- inla.spde.make.A(mesh, loc, group = time, n.group = k)
stk <- inla.stack(data = list(y = y), A = list(A), effects = list(c(idx, list(Intercept = 1))), tag = "est")
r3 <- golden_inla(y ~ -1 + Intercept + f(field, model = spde3g),
                  data = inla.stack.data(stk, spde3g = spde3g), family = "gaussian",
                  control.predictor = list(A = inla.stack.A(stk), compute = TRUE))
write_golden("spde_iid_group", inputs = c(inputs, list(A = golden_sparse(A), stack_A = golden_sparse(inla.stack.A(stk)))),
             output = c(trim(golden_extract(r3)),
                        list(spde = list(M0 = golden_sparse(spde3g$param.inla$M0),
                                         M1 = golden_sparse(spde3g$param.inla$M1),
                                         M2 = golden_sparse(spde3g$param.inla$M2),
                                         B0 = golden_matrix(spde3g$param.inla$B0),
                                         B1 = golden_matrix(spde3g$param.inla$B1),
                                         constr_A = golden_matrix(spde3g$f$extraconstr$A),
                                         constr_e = golden_vec(spde3g$f$extraconstr$e)))),
             description = "pcmatern field with n.iid.group = 3 and constr = TRUE, through a stack")
