invisible(NULL)
suppressPackageStartupMessages({ library(INLA); library(inlabru); library(fmesher) })
bru_parity <- list(num.threads = "1:1", safe = FALSE, bru_verbose = 0, control.inla = list(cmin = 0),
                   control.compute = list(internal.opt = FALSE, smtp = "taucs"))
dolphins <- inlabru::mexdolphin_sf
hn <- function(distance, sigma) exp(-0.5 * (distance / sigma)^2)
matern <- inla.spde2.pcmatern(dolphins$mesh, prior.sigma = c(2, 0.01), prior.range = c(50, 0.01))
cmp <- ~ mySPDE(main = geometry, model = matern) +
    sigma(1, prec.linear = 1, marginal = bm_marginal(qexp, pexp, dexp, rate = 1 / 8)) +
    Intercept(1)
form <- geometry + distance ~ mySPDE + log(hn(distance, sigma)) + Intercept + log(2)
fit <- lgcp(cmp, data = dolphins$points, samplers = dolphins$samplers,
            domain = list(geometry = dolphins$mesh, distance = fm_mesh_1d((0:29) * 8 / 29)),
            formula = form, options = bru_parity)
