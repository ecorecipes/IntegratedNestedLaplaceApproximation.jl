## inlabru's spde.posterior and materncov.bands, and R-INLA's Matérn
## covariance functions.
##   matern_cov:          INLA::inla.matern.cov (correlations and covariances on
##                        R^d, the branch near zero included) and
##                        inla.matern.cov.s2 (the sphere), at a few distances;
##                        inlabru::materncov.bands on R1, R2, S1 and S2;
##   bru_spde_posterior:  a Gaussian bru fit of an inla.spde2.pcmatern field on
##                        a 2-D mesh, and spde.posterior() of its range,
##                        log.range, variance, log.variance, Matérn correlation
##                        and covariance;
##   bru_spde_posterior_1d: the same for an inla.spde2.matern field on a 1-D mesh.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(inlabru)
})

## The golden protocol of golden_inla(), passed through bru's options.
bru_golden_options <- list(
    num.threads = "1:1", safe = FALSE, bru_verbose = 0,
    control.inla = list(cmin = 0),
    control.compute = list(config = TRUE, internal.opt = FALSE, smtp = "taucs")
)

bru_extract <- function(fit) {
    out <- golden_extract(fit)
    out$bru <- list(
        inlabru = as.character(packageVersion("inlabru")),
        n_inla = length(fit$bru_iinla$states)
    )
    out$marginals_random <- NULL
    out$configs <- NULL
    out
}

## spde.posterior's six outputs: the marginals with their median and
## quantile bounds (attribute "summary"), and the Matérn curves.
spde_posterior_outputs <- function(fit, name) {
    out <- list()
    for (what in c("range", "log.range", "variance", "log.variance")) {
        p <- spde.posterior(fit, name, what = what)
        s <- attr(p, "summary")
        out[[what]] <- list(marginal = list(x = p[[1]], y = p[[2]]), median = s$median, lq = s$lq, uq = s$uq,
                            inner = list(x = s$inner.marg[[1]], y = s$inner.marg[[2]]))
    }
    for (what in c("matern.correlation", "matern.covariance")) {
        out[[what]] <- golden_df(as.data.frame(unclass(spde.posterior(fit, name, what = what))))
    }
    out
}

## R-INLA's Matérn covariance functions and inlabru's credible bands.
x <- c(0, 1e-9, 1e-3, 0.05, 0.3, 1, 2.5)
matern <- list()
for (nu in c(0.5, 1, 1.5, 2.3)) {
    for (d in 1:2) {
        for (corr in c(TRUE, FALSE)) {
            matern[[length(matern) + 1]] <- list(nu = nu, kappa = 2.7, d = d, corr = corr,
                                                 value = INLA::inla.matern.cov(nu, 2.7, x, d = d, corr = corr))
        }
    }
}
sphere <- lapply(c(0.5, 1, 1.7), function(nu) {
    list(nu = nu, kappa = 3.1, value = INLA::inla.matern.cov.s2(nu, 3.1, x, norm.corr = FALSE))
})
dist <- seq(0, 3, length.out = 31)
band <- function(b) golden_df(as.data.frame(b))
bands <- list(
    R1_correlation = band(materncov.bands("R1", dist, list(mean = 0.2, sd = 0.3))),
    R2_correlation = band(materncov.bands("R2", dist, list(mean = 0.2, sd = 0.3))),
    R2_covariance = band(materncov.bands("R2", dist, list(mean = 0.2, sd = 0.3), list(mean = -0.5, sd = 0.4))),
    R2_covariance_sd0 = band(materncov.bands("R2", dist, list(mean = 0.2, sd = 0.3), list(mean = -0.5, sd = 0))),
    R1_covariance_n16 = band(materncov.bands("R1", dist, 0.2, list(mean = -0.5, sd = 0.4), quantile = 0.8, n = 16)),
    S1_covariance = band(materncov.bands("S1", dist, list(mean = 0.2, sd = 0.3), list(mean = -0.5, sd = 0.4), S1.L = 4)),
    S2_correlation = band(materncov.bands("S2", dist, list(mean = -0.5, sd = 0.3))),
    S2_covariance = band(materncov.bands("S2", dist, list(mean = -0.5, sd = 0.3), list(mean = 0.1, sd = 0.2)))
)
write_golden("matern_cov",
             inputs = list(x = x, dist = dist),
             output = list(matern = matern, sphere = sphere, bands = bands),
             description = "INLA::inla.matern.cov, inla.matern.cov.s2 and inlabru::materncov.bands")

## A pcmatern field on a 2-D mesh.
set.seed(20270601)
boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.25, 0.5), offset = c(0.1, 0.3))
n <- 70
d <- data.frame(sx = round(runif(n), 3), sy = round(runif(n), 3))
d$y <- round(1 + sin(3 * d$sx) * cos(2 * d$sy) + rnorm(n, sd = 0.2), 4)
spde <- INLA::inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
fit <- bru(~ Intercept(1) + field(cbind(sx, sy), model = spde), bru_obs(y ~ ., family = "gaussian", data = d),
           options = bru_golden_options)
write_golden("bru_spde_posterior",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv), data = as.list(d),
                           prior_range = c(0.5, 0.5), prior_sigma = c(1, 0.5)),
             output = c(bru_extract(fit), list(spde_posterior = spde_posterior_outputs(fit, "field"))),
             description = "inlabru::spde.posterior of a pcmatern field on a 2-D mesh (Gaussian bru fit)")

## A matern field on a 1-D mesh.
set.seed(20270602)
knots <- seq(0, 10, by = 0.5)
mesh1 <- fm_mesh_1d(knots)
d1 <- data.frame(x = round(runif(80, 0, 10), 3))
d1$y <- round(sin(d1$x) + rnorm(80, sd = 0.3), 4)
## An explicit prior mean: R-INLA's default for 1-D meshes has a bug (4 pi for
## (4 pi)^(d/2)), which the package corrects.
spde1 <- INLA::inla.spde2.matern(mesh1, alpha = 2, theta.prior.mean = c(0, 0))
fit1 <- bru(~ Intercept(1) + field(x, model = spde1), bru_obs(y ~ ., family = "gaussian", data = d1),
            options = bru_golden_options)
write_golden("bru_spde_posterior_1d",
             inputs = list(knots = knots, data = as.list(d1)),
             output = c(bru_extract(fit1), list(spde_posterior = spde_posterior_outputs(fit1, "field"))),
             description = "inlabru::spde.posterior of an inla.spde2.matern field on a 1-D mesh (Gaussian bru fit)")
