invisible(NULL)
suppressPackageStartupMessages({ library(INLA); library(inlabru) })
bru_parity <- list(num.threads = "1:1", safe = FALSE, bru_verbose = 0, control.inla = list(cmin = 0),
                   control.compute = list(internal.opt = FALSE, smtp = "taucs"))
gorillas <- inlabru::gorillas_sf
matern <- inla.spde2.pcmatern(gorillas$mesh, prior.sigma = c(0.1, 0.01), prior.range = c(0.01, 0.01))
cmp <- geometry ~ field(geometry, model = matern) + Intercept(1)
fit <- lgcp(cmp, gorillas$nests, samplers = gorillas$boundary, domain = list(geometry = gorillas$mesh),
            options = bru_parity)
fit_plots <- lgcp(cmp, gorillas$plotsample$nests, samplers = gorillas$plotsample$plots,
                  domain = list(geometry = gorillas$mesh), options = bru_parity)
