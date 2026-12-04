## Bit-for-bit parity of INLACompat's GCPO with R-INLA's for a model with a
## control.predictor matrix (deterministic runs, see test/reference/README.md):
## the SPDEtoy data through an estimation stack (Gaussian response, intercept
## and an spde2.pcmatern field), whose GCPO groups (num.level.sets = 3) R-INLA
## builds from the observations, its APredictor rows, alone. The CPO and the
## GCPO values, PIT values, groups, means, sds and Kullback-Leibler
## divergences, with the summaries and marginal likelihoods of the fit.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE, safe = FALSE)
spdetoy <- read.csv(file.path("vignettes", "52_spde_intro", "spdetoy.csv"))
coords <- as.matrix(spdetoy[, c("s1", "s2")])
n <- nrow(spdetoy)
domain <- cbind(c(0, 1, 1, 0.7, 0), c(0, 0, 0.7, 1, 1))
mesh <- fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.092, 0.2))
spde <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(0.3, 0.5), prior.sigma = c(10, 0.01))
stk <- inla.stack(data = list(y = spdetoy$y), A = list(inla.spde.make.A(mesh, loc = coords), 1),
                  effects = list(i = 1:spde$n.spde, beta0 = rep(1, n)), tag = "est")
r <- golden_inla(y ~ 0 + beta0 + f(i, model = spde), data = inla.stack.data(stk),
                 control.predictor = list(A = inla.stack.A(stk), compute = TRUE),
                 control.compute = list(cpo = TRUE, control.gcpo = list(enable = TRUE, num.level.sets = 3)))
out <- golden_extract(r)
out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar",
      "summary_linear_predictor", "summary_fitted_values", "joint_hyper", "configs")] <- NULL
out$mode$x <- NULL
write_golden("compat_parity_gcpo_stack",
             inputs = list(y = spdetoy$y, s1 = spdetoy$s1, s2 = spdetoy$s2,
                           mesh_loc = golden_matrix(mesh$loc[, 1:2]), mesh_tv = golden_matrix(mesh$graph$tv)),
             output = out,
             description = "SPDEtoy through inla.stack with GCPO (num.level.sets = 3): groups from the observations")
