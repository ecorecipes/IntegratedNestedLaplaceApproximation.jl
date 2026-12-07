## R-INLA's remaining prior names in fits, for test/latent/test_prior_gaps.jl
## (deterministic, TAUCS):
## * ref.ar, the joint reference prior of an AR(p) model's partial
##   autocorrelations (p = 1, 2, 3);
## * pc.ar, the joint PC prior of the partial autocorrelations from the
##   first (the official inla program evaluated it with its order unset, -1:
##   a constant of about 9.1e10 for the first partial autocorrelation, the
##   others keeping their own priors; fix/100-pc-ar-order-unset);
## * jeffreystdf, Jeffreys' prior of a Student-t likelihood's degrees of
##   freedom;
## * pc.spde.GA, the experimental joint PC prior of an spde2 model's
##   (log range, log sigma), on the SPDEtoy data's estimation stack.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))

extract <- function(r) {
    out <- golden_extract(r)
    out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar",
          "summary_linear_predictor", "summary_fitted_values", "joint_hyper")] <- NULL
    out$mode$x <- NULL
    out$configs <- NULL
    out
}

set.seed(20261201)
n <- 80
ar_data <- data.frame(t = 1:n)
ar_data$y <- round(as.numeric(arima.sim(n = n, list(ar = c(0.5, -0.3, 0.2)))) + rnorm(n, sd = 0.3), 4)
ar_fit <- function(order, hyper) {
    extract(golden_inla(y ~ 1 + f(t, model = "ar", order = order, hyper = hyper), data = ar_data))
}
ref_ar <- lapply(1:3, function(p) ar_fit(p, list(theta2 = list(prior = "ref.ar", param = numeric(0)))))
names(ref_ar) <- paste0("order", 1:3)
pc_ar <- ar_fit(2, list(theta2 = list(prior = "pc.ar", param = 1)))

t_data <- data.frame(x = round(rnorm(n), 3))
t_data$y <- round(1 + 0.5 * t_data$x + 0.4 * rt(n, df = 4), 4)
jeffreys <- extract(golden_inla(y ~ 1 + x, family = "t", data = t_data,
                                control.family = list(hyper = list(dof = list(prior = "jeffreystdf",
                                                                              param = numeric(0))))))

spdetoy <- read.csv(file.path("vignettes", "52_spde_intro", "spdetoy.csv"))
coords <- as.matrix(spdetoy[, c("s1", "s2")])
domain <- cbind(c(0, 1, 1, 0.7, 0), c(0, 0, 0.7, 1, 1))
mesh <- fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.092, 0.2))
spde <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(0.3, 0.5), prior.sigma = c(10, 0.01))
stk <- inla.stack(data = list(y = spdetoy$y), A = list(inla.spde.make.A(mesh, loc = coords), 1),
                  effects = list(i = 1:spde$n.spde, beta0 = rep(1, nrow(spdetoy))), tag = "est")
ga <- extract(golden_inla(y ~ 0 + beta0 + f(i, model = spde,
                                            hyper = list(theta1 = list(prior = "pc.spde.GA",
                                                                       param = c(0.3, 0.5, 10, 0.01)))),
                          data = inla.stack.data(stk), control.predictor = list(A = inla.stack.A(stk))))

write_golden("prior_gaps",
             inputs = list(ar = list(t = ar_data$t, y = ar_data$y), t = list(x = t_data$x, y = t_data$y),
                           spde = list(y = spdetoy$y, s1 = spdetoy$s1, s2 = spdetoy$s2,
                                       mesh_loc = golden_matrix(mesh$loc[, 1:2]),
                                       mesh_tv = golden_matrix(mesh$graph$tv))),
             output = list(ref_ar = ref_ar, pc_ar = pc_ar, jeffreys = jeffreys, ga = ga),
             description = "ref.ar (AR 1-3), pc.ar, jeffreystdf and pc.spde.GA fits")
