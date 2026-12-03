invisible(NULL)
suppressPackageStartupMessages({ library(INLA); library(inlabru); library(fmesher); library(sf) })
bru_parity <- list(num.threads = "1:1", safe = FALSE, bru_verbose = 0, control.inla = list(cmin = 0),
                   control.compute = list(internal.opt = FALSE, smtp = "taucs"))
gorillas <- inlabru::gorillas_sf
nests <- gorillas$nests
mesh <- gorillas$mesh
boundary <- gorillas$boundary
matern <- inla.spde2.pcmatern(mesh, prior.range = c(0.1, 0.01), prior.sigma = c(1, 0.01))
cmp <- ~ Common(geometry, model = matern) + Difference(geometry, model = matern) + Intercept(1)
lik_major <- bru_obs("cp", formula = geometry ~ Intercept + Common + Difference / 2,
                     data = nests[nests$group == "major", ], samplers = boundary, domain = list(geometry = mesh))
lik_minor <- bru_obs("cp", formula = geometry ~ Intercept + Common - Difference / 2,
                     data = nests[nests$group == "minor", ], samplers = boundary, domain = list(geometry = mesh))
fit_joint <- bru(cmp, lik_major, lik_minor, options = bru_parity)
nests$group_major <- nests$group == "major"
lik_product <- bru_obs("cp", formula = geometry + group_major ~ Intercept + Common + (group_major - 0.5) * Difference,
                       data = nests, samplers = boundary,
                       domain = list(geometry = mesh, group_major = c(0, 1)))
fit_product <- bru(cmp, lik_product, options = bru_parity)
counts <- gorillas$plotsample$counts
plots <- gorillas$plotsample$plots
cmp_counts <- ~ field(geometry, model = matern) + Intercept(1)
lik_counts <- bru_obs(count ~ Intercept + field, family = "poisson", response_data = counts,
                      samplers = plots, domain = list(geometry = mesh), aggregate = "logsumexp")
fit_counts <- bru(cmp_counts, lik_counts, options = bru_parity)
