## R-INLA's Matérn covariance functions where matern_cov.json (made by
## bru_spde_posterior.R) does not go: inla.matern.cov's oscillating models
## (theta; d = 1 by cosines, d = 2 by besselJ; with and without norm.corr),
## its limiting and negative smoothness (nu = 0, nu < 0, corr with nu <= 0),
## and inla.matern.cov.s2 with theta and norm.corr.
source(file.path("test", "reference", "R", "golden_io.R"))

x <- c(0, 1e-9, 0.01, 0.1, 0.5, 1, 2, 4)
osc <- list()
for (nu in c(0.5, 1.5)) for (theta in c(0.3, -0.5)) for (d in 1:2) for (norm in c(FALSE, TRUE)) {
    osc[[length(osc) + 1]] <- list(nu = nu, kappa = 2, theta = theta, d = d, norm_corr = norm,
                                   value = INLA::inla.matern.cov(nu, 2, x, d = d, theta = theta, norm.corr = norm))
}
limits <- list(
    list(nu = 0, d = 2, corr = FALSE, value = INLA::inla.matern.cov(0, 2, x, d = 2)),
    list(nu = -0.3, d = 1, corr = FALSE, value = INLA::inla.matern.cov(-0.3, 2, x, d = 1)),
    list(nu = 0, d = 1, corr = TRUE, value = INLA::inla.matern.cov(0, 2, x, d = 1, corr = TRUE)),
    list(nu = -0.3, d = 2, corr = TRUE, value = INLA::inla.matern.cov(-0.3, 2, x, d = 2, corr = TRUE)))
s2 <- list(
    list(nu = 1, theta = 0.4, norm_corr = FALSE, value = INLA::inla.matern.cov.s2(1, 3, x[x <= pi], theta = 0.4)),
    list(nu = 0.7, theta = -0.2, norm_corr = TRUE,
         value = INLA::inla.matern.cov.s2(0.7, 3, x[x <= pi], theta = -0.2, norm.corr = TRUE)))
write_golden("matern_cov_oscillating", inputs = list(x = x),
             output = list(oscillating = osc, limits = limits, s2 = s2),
             description = "R-INLA's inla.matern.cov (theta, norm.corr, nu <= 0) and inla.matern.cov.s2 (theta, norm.corr)")
